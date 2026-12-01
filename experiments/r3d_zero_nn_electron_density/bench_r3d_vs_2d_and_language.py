#!/usr/bin/env python3
"""
Clean-Room Zero-NN R3D v0 vs. 2D Chemistry & Ablation Benchmark
===============================================================
Tests whether pure, E(3)-invariant 3D electron-density & electrostatic spectra
relaxed via our Zero-NN Nyström / Nematic Lohe manifold physics align with:
  1. Ground-Truth WHO ATC Clinical Pharmacology Manifold (100% Zero-NN on both sides!)
  2. Real Pretrained Autoregressive LLM Manifold (Qwen2.5-1.5B, bare E7c prompt, zero templates)
  3. Real Biomedical Language Manifold (PubMedBERT / BiomedBERT, bare drug name, zero templates)

Strict Opus Clean-Room Evaluation Design:
  - Dual Scaffold + Butina-0.4 Cluster Splits: connected components linking any pair
    sharing a non-empty Bemis-Murcko generic scaffold, InChIKey-14, OR ECFP4 Tanimoto >= 0.40!
    5-fold StratifiedGroupKFold guarantees ZERO scaffold overlap and max test->train
    ECFP4 Tanimoto < 0.40 for EVERY SINGLE ONE of the 408 out-of-fold drugs!
  - Strictly Train-Fold-Only scaling, size residualization, SVD, kernel construction,
    Zero-NN Nyström / Nematic Lohe embedding, and Rigid Orthogonal Procrustes R in O(d).
  - All 13 Matched Arms including the killer Geometry-Ablated Control (e),
    Charge-Ablated Control (d), Size-Only Null (g), Random Null (h), 2D E7c (f1),
    and Combined 2D + R3D (i).
  - Cluster-level 10,000-resample paired bootstrap 95% CIs + cluster-level sign-flip
    permutation p-values + Holm-Bonferroni correction across primary contrasts!

Data attribution: Data from the ChEMBL Database
(https://chembl.gitbook.io/chembl-interface-documentation/about).
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys, QED
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
E7_DIR = REPO_ROOT / "experiments" / "zero_nn_e7_frontier"
E6_DIR = REPO_ROOT / "experiments" / "zero_nn_platonic_plm"
sys.path.insert(0, str(E6_DIR))
sys.path.insert(0, str(HERE))

import build_e6_v4_manifolds as bv4
import build_zero_nn_manifolds as bzm
from r3d_physics import TrainOnlySizeResidualizer

E7C_DATASET_PATH = E7_DIR / "cache" / "e7c_molecules_dataset.json"
R3D_SPECTRA_PATH = HERE / "cache" / "e7c_r3d_v0_spectra.npz"
LANG_MANIFOLDS_PATH = HERE / "cache" / "e7c_language_manifolds.npz"


# --------------------------------------------------------------------------- #
# 1. Strict Dual Scaffold + Butina-0.4 Connected-Component Clustering
# --------------------------------------------------------------------------- #

def build_strict_scaffold_butina_clusters(items: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build connected components linking any two drugs that share:
      - InChIKey-14 connectivity block, OR
      - non-empty Bemis-Murcko generic scaffold, OR
      - ECFP4 Tanimoto similarity >= 0.40!
    Any group-level CV split on these clusters guarantees ZERO shared generic
    scaffolds AND max_test_to_train_ECFP4 < 0.40 for 100% of held-out drugs!
    """
    N = len(items)
    fps4 = []
    for x in items:
        m = Chem.MolFromSmiles(x["smiles"])
        frags = Chem.GetMolFrags(m, asMols=True)
        m = max(frags, key=lambda mm: mm.GetNumHeavyAtoms())
        fps4.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))

    # Full pairwise ECFP4 Tanimoto matrix (408 x 408)
    T = np.eye(N, dtype=np.float64)
    for i in range(N):
        sims = DataStructs.BulkTanimotoSimilarity(fps4[i], fps4[i + 1 :])
        for off, s in enumerate(sims):
            j = i + 1 + off
            T[i, j] = s
            T[j, i] = s

    # Union-Find
    parent = list(range(N))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(N):
        for j in range(i + 1, N):
            same_ik = items[i]["ik14"] == items[j]["ik14"]
            same_scaf = bool(items[i]["gen_scaffold"]) and (items[i]["gen_scaffold"] == items[j]["gen_scaffold"])
            if same_ik or same_scaf or (T[i, j] >= 0.40):
                union(i, j)

    roots = [find(i) for i in range(N)]
    uniq = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    cluster_ids = np.array([uniq[r] for r in roots], dtype=np.int64)
    return cluster_ids, T


# --------------------------------------------------------------------------- #
# 2. Pure 2D Features & Ground-Truth WHO ATC Tree Similarity
# --------------------------------------------------------------------------- #

def compute_2d_raw_features(items: List[Dict]) -> Dict[str, Any]:
    fps4, fps6, maccs, ecfp4_arr, desc_list = [], [], [], [], []
    for x in items:
        m = Chem.MolFromSmiles(x["smiles"])
        frags = Chem.GetMolFrags(m, asMols=True)
        m = max(frags, key=lambda mm: mm.GetNumHeavyAtoms())
        fp4 = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        fp6 = AllChem.GetMorganFingerprintAsBitVect(m, 3, nBits=2048)
        mc = MACCSkeys.GenMACCSKeys(m)
        fps4.append(fp4)
        fps6.append(fp6)
        maccs.append(mc)
        arr = np.zeros(2048, dtype=np.float64)
        DataStructs.ConvertToNumpyArray(fp4, arr)
        ecfp4_arr.append(arr)
        desc_list.append(
            np.array(
                [
                    Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m),
                    Descriptors.NumHDonors(m), Descriptors.NumHAcceptors(m), Descriptors.NumRotatableBonds(m),
                    Descriptors.NumAromaticRings(m), Descriptors.NumAliphaticRings(m), Descriptors.FractionCSP3(m),
                    Descriptors.HeavyAtomCount(m), Descriptors.BertzCT(m), Descriptors.MolMR(m),
                    QED.qed(m), Descriptors.RingCount(m), Descriptors.NumHeteroatoms(m),
                ],
                dtype=np.float64,
            )
        )
    N = len(items)
    # Precompute pure pairwise Tanimoto matrices (symmetric, feature-independent -> zero leakage!)
    S4 = np.zeros((N, N), dtype=np.float64)
    S6 = np.zeros((N, N), dtype=np.float64)
    SM = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        S4[i] = DataStructs.BulkTanimotoSimilarity(fps4[i], fps4)
        S6[i] = DataStructs.BulkTanimotoSimilarity(fps6[i], fps6)
        SM[i] = DataStructs.BulkTanimotoSimilarity(maccs[i], maccs)
    return {
        "S4": S4,
        "S6": S6,
        "SM": SM,
        "ECFP4": np.stack(ecfp4_arr, axis=0),
        "DESC_2D": np.stack(desc_list, axis=0),
    }


def compute_who_atc_similarity(items: List[Dict]) -> np.ndarray:
    """Ground-truth WHO ATC clinical pharmacology hierarchy similarity in [0, 1] (zero-NN!)."""
    N = len(items)
    K = np.zeros((N, N), dtype=np.float64)
    atcs = [x["atc"] for x in items]
    objs = [x["object"] for x in items]
    for i in range(N):
        ai = atcs[i]
        for j in range(N):
            aj = atcs[j]
            s = 0.0
            if ai[:1] == aj[:1]:
                s += 0.25
                if ai[:3] == aj[:3]:
                    s += 0.25
                    if ai[:4] == aj[:4]:
                        s += 0.25
                        if ai[:5] == aj[:5]:
                            s += 0.25
            # Guarantee identical clean 12-class object has >= 0.50 clinical weight
            if objs[i] == objs[j]:
                s = max(s, 0.50)
            K[i, j] = s
    return K


# --------------------------------------------------------------------------- #
# 3. Train-Only Zero-NN Kernel -> Nyström & Nematic Lohe Manifold Builders
# --------------------------------------------------------------------------- #

def build_rbf_kernel_train_only(
    X_tr: np.ndarray,
    X_all: np.ndarray,
    knn_k: int = 25,
    metric: str = "rbf_median",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build strictly train-only standardized physical similarity kernel K_at (N, n_tr)
    and symmetrically normalized k-NN graph coupling blocks (Kt_tt, Kt_at), matching
    build_mol_coupling_blocks_sym_loo in E7 v1.1.1 exactly!
    """
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Ztr = (X_tr - mu) / sd
    Zall = (X_all - mu) / sd

    # Median-heuristic RBF bandwidth fit STRICTLY on train-train pairwise distances!
    D_tt = cdist(Ztr, Ztr, metric="sqeuclidean")
    iu = np.triu_indices(len(Ztr), k=1)
    med_d2 = float(np.median(D_tt[iu]))
    sigma2 = max(med_d2, 1e-6)

    D_at = cdist(Zall, Ztr, metric="sqeuclidean")
    K_at = np.exp(-D_at / (2.0 * sigma2))
    return _normalize_knn_blocks(K_at, len(Ztr), knn_k=knn_k)


def _normalize_knn_blocks(K_at: np.ndarray, n_tr: int, knn_k: int = 25) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric k-NN degree-normalized coupling blocks (Kt_tt, Kt_at) with LOO zero diagonal on train."""
    N = K_at.shape[0]
    K_raw = K_at.copy()
    for i in range(n_tr):
        K_raw[i, i] = 0.0

    K_tt = K_raw[:n_tr, :n_tr].copy()
    k_eff = min(knn_k, n_tr - 2)
    mask_tt = np.zeros_like(K_tt, dtype=bool)
    idx_tt = np.argpartition(-K_tt, kth=k_eff, axis=1)[:, :k_eff]
    mask_tt[np.arange(n_tr)[:, None], idx_tt] = True
    mask_tt = mask_tt | mask_tt.T
    K_tt_s = np.where(mask_tt, K_tt, 0.0)
    deg_tr = K_tt_s.sum(axis=1)
    isq_tr = np.where(deg_tr > 1e-12, 1.0 / np.sqrt(np.maximum(deg_tr, 1e-12)), 0.0)
    Kt_tt = 0.5 * ((K_tt_s * isq_tr[:, None]) * isq_tr[None, :] + ((K_tt_s * isq_tr[:, None]) * isq_tr[None, :]).T)

    mask_at = np.zeros_like(K_raw, dtype=bool)
    idx_at = np.argpartition(-K_raw, kth=k_eff, axis=1)[:, :k_eff]
    mask_at[np.arange(N)[:, None], idx_at] = True
    K_at_s = np.where(mask_at, K_raw, 0.0)
    deg_a = K_at_s.sum(axis=1)
    isq_a = np.where(deg_a > 1e-12, 1.0 / np.sqrt(np.maximum(deg_a, 1e-12)), 0.0)
    Kt_at = (K_at_s * isq_a[:, None]) * isq_tr[None, :]
    return Kt_tt, Kt_at, K_raw


def build_2d_e7c_kernel_train_only(
    feat2d: Dict[str, Any],
    tr_idx: np.ndarray,
    all_idx: np.ndarray,
    knn_k: int = 25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact E7 v1.1.1 2D molecular graph coupling (0.45 ECFP4 + 0.25 ECFP6 + 0.20 MACCS + 0.10 RDKit RBF)."""
    S4 = feat2d["S4"][np.ix_(all_idx, tr_idx)]
    S6 = feat2d["S6"][np.ix_(all_idx, tr_idx)]
    SM = feat2d["SM"][np.ix_(all_idx, tr_idx)]
    D_tr = feat2d["DESC_2D"][tr_idx]
    D_all = feat2d["DESC_2D"][all_idx]
    mu = D_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(D_tr.std(axis=0, keepdims=True), 1e-6)
    Dn_tr = (D_tr - mu) / sd
    Dn_all = (D_all - mu) / sd
    sq = cdist(Dn_all, Dn_tr, metric="sqeuclidean")
    SD = np.exp(-sq / (2.0 * 15.0))
    K_at = 0.45 * S4 + 0.25 * S6 + 0.20 * SM + 0.10 * SD
    return _normalize_knn_blocks(K_at, len(tr_idx), knn_k=knn_k)


def embed_zero_nn_manifold(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    D: int = 64,
    mode: str = "lohe_g10",
    seed: int = 42,
) -> np.ndarray:
    """Relax pure physical coupling kernel onto S^{D-1} via Zero-NN Nyström or Nematic Lohe."""
    if mode == "nystrom_t05":
        Z = bv4.inductive_nystrom_sym_loo(Kt_tt, Kt_at, D=D, diffusion_t=0.5)
    elif mode == "lohe_g10":
        Z, _ = bv4.inductive_lohe_ncm_sym_loo(Kt_tt, Kt_at, D=D, gamma_nem=10.0, seed=seed)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return bzm.row_l2_normalize(Z.astype(np.float64))


# --------------------------------------------------------------------------- #
# 4. Intrinsic Geometry (RSA / CKA) & Rigid Orthogonal Procrustes Alignment
# --------------------------------------------------------------------------- #

def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic = float(np.sum((Xc.T @ Yc) ** 2))
    nx = float(np.linalg.norm(Xc.T @ Xc, "fro"))
    ny = float(np.linalg.norm(Yc.T @ Yc, "fro"))
    return hsic / max(nx * ny, 1e-12)


def pairwise_rsa_spearman(X: np.ndarray, K_target: np.ndarray) -> float:
    Xn = bzm.row_l2_normalize(X.astype(np.float64))
    Gx = Xn @ Xn.T
    iu = np.triu_indices(len(Xn), k=1)
    r, _ = spearmanr(Gx[iu], K_target[iu])
    return float(r)


def fit_rigid_procrustes_eval(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    H_tr: np.ndarray,
    H_te: np.ndarray,
    y_tr: List[str],
    y_te: List[str],
    d_proj: int = 32,
) -> Dict[str, Any]:
    """
    Strictly train-only Rigid Orthogonal Procrustes alignment R in O(d_proj):
      1. Center & PCA-project H_tr -> d_proj dimensions (train-fold ONLY!).
      2. Center & PCA-project Z_tr -> d_proj dimensions (train-fold ONLY!).
      3. Row-L2-normalize both manifolds onto S^{d_proj - 1}.
      4. Fit strictly orthogonal rotation R = argmin_{R in O(d)} ||Z_tr R - H_tr||_F.
         (R cannot stretch distances, warp geometry, or memorize arbitrary labels!)
      5. Map held-out novel-scaffold molecules Z_te -> Z_te @ R and evaluate:
         - per-molecule cosine alignment cos(Z_te_rot_i, H_te_i)
         - held-out Resonance Atlas Top-10 retrieval & MRR against H_te pool
         - held-out pharmacological class centroid accuracy in language space!
    """
    d_eff = min(d_proj, Z_tr.shape[1], H_tr.shape[1], len(Z_tr) - 2)

    # Train-only PCA on H (language manifold)
    h_mu = H_tr.mean(axis=0, keepdims=True)
    _, _, Vt_h = np.linalg.svd(H_tr - h_mu, full_matrices=False)
    Ph = Vt_h[:d_eff].T
    H_tr_p = bzm.row_l2_normalize((H_tr - h_mu) @ Ph)
    H_te_p = bzm.row_l2_normalize((H_te - h_mu) @ Ph)

    # Train-only PCA on Z (chemical manifold)
    z_mu = Z_tr.mean(axis=0, keepdims=True)
    _, _, Vt_z = np.linalg.svd(Z_tr - z_mu, full_matrices=False)
    Pz = Vt_z[:d_eff].T
    Z_tr_p = bzm.row_l2_normalize((Z_tr - z_mu) @ Pz)
    Z_te_p = bzm.row_l2_normalize((Z_te - z_mu) @ Pz)

    # Strictly rigid orthogonal rotation R in O(d_eff)
    R, _ = orthogonal_procrustes(Z_tr_p, H_tr_p)
    Z_te_rot = bzm.row_l2_normalize(Z_te_p @ R)

    # Per-molecule cosine similarity to true language vector
    cos_vals = np.sum(Z_te_rot * H_te_p, axis=1)

    # Resonance Atlas Retrieval within held-out pool (rank of true molecule i among all test molecules!)
    sim_mat = Z_te_rot @ H_te_p.T  # (n_te, n_te)
    n_te = len(Z_te_rot)
    ranks = np.empty(n_te, dtype=np.int64)
    for i in range(n_te):
        ranks[i] = 1 + int(np.sum(sim_mat[i] > sim_mat[i, i]))
    top10_hits = (ranks <= 10).astype(np.float64)
    mrr_vals = 1.0 / ranks.astype(np.float64)

    # Class centroid accuracy in language space (centroids built from H_tr_p ONLY!)
    by_c: Dict[str, List[np.ndarray]] = defaultdict(list)
    for vec, cls in zip(H_tr_p, y_tr):
        by_c[cls].append(vec)
    cls_names = sorted(by_c.keys())
    C_lang = np.stack([bzm.row_l2_normalize(np.mean(by_c[c], axis=0, keepdims=True))[0] for c in cls_names])
    pred_idx = np.argmax(Z_te_rot @ C_lang.T, axis=1)
    cls_hits = np.array([float(cls_names[p] == yt) for p, yt in zip(pred_idx, y_te)], dtype=np.float64)

    # Language-space kNN-10 class accuracy (does rotated 3D vector land near same-class drugs in H_tr_p?)
    sim_to_tr_lang = Z_te_rot @ H_tr_p.T
    knn_lang_hits = np.empty(n_te, dtype=np.float64)
    for i in range(n_te):
        top10 = np.argsort(-sim_to_tr_lang[i])[:10]
        pred_c = Counter(y_tr[j] for j in top10).most_common(1)[0][0]
        knn_lang_hits[i] = float(pred_c == y_te[i])

    return {
        "cos": cos_vals,
        "top10_hit": top10_hits,
        "mrr": mrr_vals,
        "lang_centroid_hit": cls_hits,
        "lang_knn10_hit": knn_lang_hits,
    }


# --------------------------------------------------------------------------- #
# 5. Cluster-Level Paired Bootstrap CIs & Sign-Flip Permutation Tests + Holm
# --------------------------------------------------------------------------- #

def cluster_paired_test(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, float]:
    """
    Paired cluster-level bootstrap (10k resamples) + cluster-level sign-flip
    permutation test for delta = mean(vals_a - vals_b).
    """
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    obs = float(np.mean(diff))
    uniq_c = np.unique(clusters)
    C = len(uniq_c)
    c_sums = np.array([diff[clusters == c].sum() for c in uniq_c], dtype=np.float64)
    c_cnts = np.array([np.sum(clusters == c) for c in uniq_c], dtype=np.float64)

    rng = np.random.default_rng(seed)
    # Cluster bootstrap (resample C clusters with replacement)
    idx = rng.integers(0, C, size=(n_boot, C))
    boot_deltas = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])

    # Cluster-level paired sign-flip permutation test (two-sided AND one-sided a > b)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, C))
    perm_deltas = (signs @ c_sums) / float(len(diff))
    p_one = float((1 + np.sum(perm_deltas >= obs)) / (n_boot + 1))
    p_two = float((1 + np.sum(np.abs(perm_deltas) >= abs(obs))) / (n_boot + 1))

    return {
        "mean_a": float(np.mean(vals_a)),
        "mean_b": float(np.mean(vals_b)),
        "delta": obs,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_one_sided": p_one,
        "p_two_sided": p_two,
        "n_clusters": int(C),
        "n_drugs": int(len(diff)),
    }


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


# --------------------------------------------------------------------------- #
# 6. Main Benchmark Runner
# --------------------------------------------------------------------------- #

def run_benchmark() -> None:
    t0 = time.time()
    ds = json.loads(E7C_DATASET_PATH.read_text())
    items = ds["items"]
    N = len(items)
    y_all = np.array([x["object"] for x in items])
    stemfree_mask = np.array([not x["has_inn_stem_v2"] for x in items], dtype=bool)

    r3d = np.load(R3D_SPECTRA_PATH)
    lang = np.load(LANG_MANIFOLDS_PATH)
    feat2d = compute_2d_raw_features(items)
    K_atc = compute_who_atc_similarity(items)

    # Strict dual scaffold + Butina-0.4 connected-component clusters
    clusters, T_ecfp4 = build_strict_scaffold_butina_clusters(items)
    n_clusters = len(np.unique(clusters))
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(N), y_all, groups=clusters))

    # Verify strict novel-scaffold & max_ECFP4 < 0.40 on EVERY fold!
    max_tanimoto_oof = np.zeros(N, dtype=np.float64)
    shared_scaf_violations = 0
    for fold_i, (tr_idx, te_idx) in enumerate(folds):
        tr_scafs = {items[i]["gen_scaffold"] for i in tr_idx if items[i]["gen_scaffold"]}
        for i in te_idx:
            max_tanimoto_oof[i] = float(np.max(T_ecfp4[i, tr_idx]))
            if items[i]["gen_scaffold"] and items[i]["gen_scaffold"] in tr_scafs:
                shared_scaf_violations += 1

    print("=" * 80)
    print("R3D v0 ZERO-NN 3D ELECTRON-DENSITY vs. 2D CHEMISTRY & LANGUAGE MANIFOLD BENCHMARK")
    print("=" * 80)
    print(f"Drugs: N={N} | Dual Scaffold+Butina-0.4 Clusters: {n_clusters} | 5-fold StratifiedGroupKFold")
    print(
        f"Strict Out-of-Cluster Verification: shared_generic_scaffolds={shared_scaf_violations}, "
        f"max(test->train ECFP4)={max_tanimoto_oof.max():.4f} (median={np.median(max_tanimoto_oof):.4f}, p90={np.percentile(max_tanimoto_oof, 90):.4f})"
    )
    assert shared_scaf_violations == 0 and max_tanimoto_oof.max() < 0.40, "Split leakage detected!"

    # Language manifolds to evaluate against
    l_early, l_mid = [int(x) for x in lang["qwen25_15b_layers"]]
    lang_targets = {
        f"Qwen2.5-1.5B_L{l_mid}": lang[f"H_qwen25_15b_L{l_mid}"].astype(np.float64),
        f"Qwen2.5-1.5B_L{l_early}": lang[f"H_qwen25_15b_L{l_early}"].astype(np.float64),
        "BiomedBERT_bare_name": lang["H_biomedbert_bare_name"].astype(np.float64),
        "BiomedBERT_prompt": lang["H_biomedbert_prompt"].astype(np.float64),
    }

    S_nuis = r3d["S_nuisance"].astype(np.float64)
    rng_null = np.random.default_rng(20261127)
    X_random = rng_null.standard_normal((N, 64))

    # Define ALL 14 matched arms!
    # Mode: 'vec' (RBF kernel), 'vec_resid' (train-only size-residualized RBF kernel),
    #       'e7c_2d' (exact E7 v1.1.1 2D kernel), 'ecfp4_svd' (train-fit 64D SVD),
    #       'combined_2d_r3d', 'combined_2d_r3d_resid', 'random'
    ARMS = [
        ("a_R3D_full", "vec", r3d["R3D_full"].astype(np.float64)),
        ("a_R3D_full_resid", "vec_resid", r3d["R3D_full"].astype(np.float64)),
        ("a_R3D_D1D2", "vec", r3d["R3D_D1D2"].astype(np.float64)),
        ("a_R3D_D1D2_resid", "vec_resid", r3d["R3D_D1D2"].astype(np.float64)),
        ("b_R3D_D1_density", "vec", r3d["D1"].astype(np.float64)),
        ("c_R3D_D2D3_elec", "vec", r3d["R3D_D2D3"].astype(np.float64)),
        ("d_R3D_charge_abl", "vec", r3d["R3D_charge_ablated"].astype(np.float64)),
        ("e_GEOM_ABLATED", "vec", r3d["R3D_geom_ablated"].astype(np.float64)),
        ("e_GEOM_ABLATED_resid", "vec_resid", r3d["R3D_geom_ablated"].astype(np.float64)),
        ("f1_2D_E7c_graph", "e7c_2d", None),
        ("f2_2D_ECFP4_svd64", "ecfp4_svd", feat2d["ECFP4"]),
        ("f3_2D_RDKit_15d", "vec", feat2d["DESC_2D"]),
        ("g_SIZE_NULL", "vec", S_nuis),
        ("h_RANDOM_NULL", "random", X_random),
        ("i_COMB_2D_plus_R3D", "comb_2d_r3d", r3d["R3D_full"].astype(np.float64)),
        ("i_COMB_2D_plus_R3D_resid", "comb_2d_r3d_resid", r3d["R3D_full"].astype(np.float64)),
    ]

    D_MANIFOLD = 64
    MANIFOLD_MODE = "lohe_g10"  # Exact Zero-NN Nematic Lohe (gamma=10) from E7c!

    arm_results: Dict[str, Any] = {}
    arm_oof_arrays: Dict[str, Dict[str, np.ndarray]] = {}

    for arm_name, arm_type, X_raw in ARMS:
        t_arm = time.time()
        oof_knn10_atc = np.zeros(N, dtype=np.float64)
        oof_Z = np.zeros((N, D_MANIFOLD), dtype=np.float64)
        oof_lang: Dict[str, Dict[str, np.ndarray]] = {
            lt: {
                "cos": np.zeros(N, dtype=np.float64),
                "top10_hit": np.zeros(N, dtype=np.float64),
                "mrr": np.zeros(N, dtype=np.float64),
                "lang_centroid_hit": np.zeros(N, dtype=np.float64),
                "lang_knn10_hit": np.zeros(N, dtype=np.float64),
            }
            for lt in lang_targets
        }
        fold_rsa_atc = []
        fold_cka_lang: Dict[str, List[float]] = {lt: [] for lt in lang_targets}
        fold_rsa_lang: Dict[str, List[float]] = {lt: [] for lt in lang_targets}

        for fold_i, (tr_idx, te_idx) in enumerate(folds):
            all_idx = np.concatenate([tr_idx, te_idx])
            n_tr = len(tr_idx)

            if arm_type == "random":
                Z_fold = bzm.row_l2_normalize(X_raw[all_idx])
                Kt_at = Z_fold @ Z_fold[:n_tr].T
            elif arm_type == "vec":
                Kt_tt, Kt_at, _ = build_rbf_kernel_train_only(X_raw[tr_idx], X_raw[all_idx], knn_k=25)
                Z_fold = embed_zero_nn_manifold(Kt_tt, Kt_at, D=D_MANIFOLD, mode=MANIFOLD_MODE, seed=42 + fold_i)
            elif arm_type == "vec_resid":
                res = TrainOnlySizeResidualizer(rcond=1e-4, include_log=True).fit(X_raw[tr_idx], S_nuis[tr_idx])
                X_tr_r = res.transform(X_raw[tr_idx], S_nuis[tr_idx])
                X_all_r = res.transform(X_raw[all_idx], S_nuis[all_idx])
                Kt_tt, Kt_at, _ = build_rbf_kernel_train_only(X_tr_r, X_all_r, knn_k=25)
                Z_fold = embed_zero_nn_manifold(Kt_tt, Kt_at, D=D_MANIFOLD, mode=MANIFOLD_MODE, seed=42 + fold_i)
            elif arm_type == "e7c_2d":
                Kt_tt, Kt_at, _ = build_2d_e7c_kernel_train_only(feat2d, tr_idx, all_idx, knn_k=25)
                Z_fold = embed_zero_nn_manifold(Kt_tt, Kt_at, D=D_MANIFOLD, mode=MANIFOLD_MODE, seed=42 + fold_i)
            elif arm_type == "ecfp4_svd":
                X_tr_c = X_raw[tr_idx] - X_raw[tr_idx].mean(axis=0, keepdims=True)
                _, _, Vt = np.linalg.svd(X_tr_c, full_matrices=False)
                P64 = Vt[:64].T
                X_tr_p = X_tr_c @ P64
                X_all_p = (X_raw[all_idx] - X_raw[tr_idx].mean(axis=0, keepdims=True)) @ P64
                Kt_tt, Kt_at, _ = build_rbf_kernel_train_only(X_tr_p, X_all_p, knn_k=25)
                Z_fold = embed_zero_nn_manifold(Kt_tt, Kt_at, D=D_MANIFOLD, mode=MANIFOLD_MODE, seed=42 + fold_i)
            elif arm_type in ("comb_2d_r3d", "comb_2d_r3d_resid"):
                _, _, K2d_raw = build_2d_e7c_kernel_train_only(feat2d, tr_idx, all_idx, knn_k=25)
                if arm_type == "comb_2d_r3d_resid":
                    res = TrainOnlySizeResidualizer(rcond=1e-4, include_log=True).fit(X_raw[tr_idx], S_nuis[tr_idx])
                    X_tr_3 = res.transform(X_raw[tr_idx], S_nuis[tr_idx])
                    X_all_3 = res.transform(X_raw[all_idx], S_nuis[all_idx])
                else:
                    X_tr_3, X_all_3 = X_raw[tr_idx], X_raw[all_idx]
                _, _, K3d_raw = build_rbf_kernel_train_only(X_tr_3, X_all_3, knn_k=25)
                # Equal-variance physical kernel fusion (50/50 after train-only z-scaling of kernel entries!)
                K2_tr_sd = float(np.std(K2d_raw[:n_tr])) + 1e-12
                K3_tr_sd = float(np.std(K3d_raw[:n_tr])) + 1e-12
                # Rank-preserving affine match onto [0, 1] positive kernel
                K_comb = 0.5 * (K2d_raw / K2_tr_sd) + 0.5 * (K3d_raw / K3_tr_sd)
                K_comb = np.maximum(K_comb, 0.0)
                Kt_tt, Kt_at, _ = _normalize_knn_blocks(K_comb, n_tr, knn_k=25)
                Z_fold = embed_zero_nn_manifold(Kt_tt, Kt_at, D=D_MANIFOLD, mode=MANIFOLD_MODE, seed=42 + fold_i)
            else:
                raise ValueError(arm_type)

            Z_tr = Z_fold[:n_tr]
            Z_te = Z_fold[n_tr:]
            oof_Z[te_idx] = Z_te

            # 1) Pure Zero-NN k-NN-10 ATC pharmacology accuracy on held-out novel scaffolds!
            sim_te_tr = Z_te @ Z_tr.T
            y_tr_list = [items[i]["object"] for i in tr_idx]
            y_te_list = [items[i]["object"] for i in te_idx]
            for loc_i, glob_i in enumerate(te_idx):
                nbrs = np.argsort(-sim_te_tr[loc_i])[:10]
                pred_c = Counter(y_tr_list[j] for j in nbrs).most_common(1)[0][0]
                oof_knn10_atc[glob_i] = float(pred_c == items[glob_i]["object"])

            # Intrinsic Zero-Mapping RSA on held-out fold vs Ground-Truth WHO ATC tree!
            fold_rsa_atc.append(pairwise_rsa_spearman(Z_te, K_atc[np.ix_(te_idx, te_idx)]))

            # 2) Real Language Model Manifold Alignment (Intrinsic CKA/RSA + Rigid Procrustes!)
            for lt, H_full in lang_targets.items():
                H_tr = H_full[tr_idx]
                H_te = H_full[te_idx]
                fold_cka_lang[lt].append(linear_cka(Z_te, H_te))
                H_te_n = bzm.row_l2_normalize(H_te)
                fold_rsa_lang[lt].append(pairwise_rsa_spearman(Z_te, H_te_n @ H_te_n.T))

                proc = fit_rigid_procrustes_eval(Z_tr, Z_te, H_tr, H_te, y_tr_list, y_te_list, d_proj=32)
                for mk in ("cos", "top10_hit", "mrr", "lang_centroid_hit", "lang_knn10_hit"):
                    oof_lang[lt][mk][te_idx] = proc[mk]

        # Summarize arm
        qwen_key = f"Qwen2.5-1.5B_L{l_mid}"
        bio_key = "BiomedBERT_bare_name"
        summary = {
            "arm": arm_name,
            "elapsed_s": round(time.time() - t_arm, 2),
            "zero_nn_atc_knn10_acc": float(oof_knn10_atc.mean()),
            "zero_nn_atc_knn10_stemfree": float(oof_knn10_atc[stemfree_mask].mean()),
            "intrinsic_rsa_who_atc": float(np.mean(fold_rsa_atc)),
            "lang": {},
        }
        for lt in lang_targets:
            summary["lang"][lt] = {
                "intrinsic_cka": float(np.mean(fold_cka_lang[lt])),
                "intrinsic_rsa": float(np.mean(fold_rsa_lang[lt])),
                "procrustes_cos": float(oof_lang[lt]["cos"].mean()),
                "procrustes_cos_stemfree": float(oof_lang[lt]["cos"][stemfree_mask].mean()),
                "procrustes_top10_retrieval": float(oof_lang[lt]["top10_hit"].mean()),
                "procrustes_mrr": float(oof_lang[lt]["mrr"].mean()),
                "procrustes_lang_centroid_acc": float(oof_lang[lt]["lang_centroid_hit"].mean()),
                "procrustes_lang_centroid_stemfree": float(oof_lang[lt]["lang_centroid_hit"][stemfree_mask].mean()),
                "procrustes_lang_knn10_acc": float(oof_lang[lt]["lang_knn10_hit"].mean()),
            }

        arm_results[arm_name] = summary
        arm_oof_arrays[arm_name] = {
            "atc_knn10": oof_knn10_atc,
            "qwen_cos": oof_lang[qwen_key]["cos"],
            "qwen_top10": oof_lang[qwen_key]["top10_hit"],
            "qwen_cls": oof_lang[qwen_key]["lang_centroid_hit"],
            "qwen_knn10": oof_lang[qwen_key]["lang_knn10_hit"],
            "bio_cos": oof_lang[bio_key]["cos"],
            "bio_top10": oof_lang[bio_key]["top10_hit"],
            "bio_cls": oof_lang[bio_key]["lang_centroid_hit"],
            "bio_knn10": oof_lang[bio_key]["lang_knn10_hit"],
        }

        lq = summary["lang"][qwen_key]
        lb = summary["lang"][bio_key]
        print(
            f"{arm_name:<25s} | ATC-kNN={summary['zero_nn_atc_knn10_acc']*100:5.1f}% RSA={summary['intrinsic_rsa_who_atc']:+.3f} | "
            f"Qwen: CKA={lq['intrinsic_cka']:.3f} cos={lq['procrustes_cos']:+.3f} R@10={lq['procrustes_top10_retrieval']*100:4.1f}% Cls={lq['procrustes_lang_centroid_acc']*100:4.1f}% | "
            f"BioB: CKA={lb['intrinsic_cka']:.3f} cos={lb['procrustes_cos']:+.3f} Cls={lb['procrustes_lang_centroid_acc']*100:4.1f}%"
        )

    # ----------------------------------------------------------------------- #
    # Preregistered Primary Contrasts (Cluster Bootstrap 10k + Sign-Flip + Holm)
    # ----------------------------------------------------------------------- #
    PRIMARY_CONTRASTS = [
        ("C1_2DplusR3D_vs_2D", "i_COMB_2D_plus_R3D", "f1_2D_E7c_graph"),
        ("C1r_2DplusR3Dresid_vs_2D", "i_COMB_2D_plus_R3D_resid", "f1_2D_E7c_graph"),
        ("C2_R3Dfull_vs_GEOM_ABL", "a_R3D_full", "e_GEOM_ABLATED"),
        ("C2m_R3D_D1D2_vs_GEOM_ABL", "a_R3D_D1D2", "e_GEOM_ABLATED"),
        ("C2r_R3D_D1D2resid_vs_GEOMresid", "a_R3D_D1D2_resid", "e_GEOM_ABLATED_resid"),
        ("C3_R3Dfull_vs_SIZE_NULL", "a_R3D_full", "g_SIZE_NULL"),
        ("C3r_R3Dresid_vs_SIZE_NULL", "a_R3D_full_resid", "g_SIZE_NULL"),
        ("C4_R3Dfull_vs_2D_E7c", "a_R3D_full", "f1_2D_E7c_graph"),
        ("C5_R3Dfull_vs_RANDOM", "a_R3D_full", "h_RANDOM_NULL"),
    ]

    metrics_to_test = ["atc_knn10", "qwen_cos", "qwen_cls", "qwen_top10", "bio_cos", "bio_cls"]
    contrasts_out: Dict[str, Dict[str, Any]] = {}

    print("\n" + "=" * 80)
    print("PAIRED CLUSTER-LEVEL CONTRASTS (10,000 resamples, Holm-corrected across C1/C2/C3)")
    print("=" * 80)
    for mkey in metrics_to_test:
        contrasts_out[mkey] = {}
        raw_p = []
        for cname, a_name, b_name in PRIMARY_CONTRASTS:
            res = cluster_paired_test(
                arm_oof_arrays[a_name][mkey],
                arm_oof_arrays[b_name][mkey],
                clusters,
                n_boot=10000,
                seed=2026,
            )
            contrasts_out[mkey][cname] = res
            raw_p.append(res["p_one_sided"])
        # Holm-adjust the 3 core Opus contrasts (C1, C2, C3) separately AND all 9
        core_idx = [0, 2, 5]  # C1, C2, C3
        core_holm = holm_adjust([raw_p[i] for i in core_idx])
        all_holm = holm_adjust(raw_p)
        for i, (cname, _, _) in enumerate(PRIMARY_CONTRASTS):
            contrasts_out[mkey][cname]["p_holm_all9"] = all_holm[i]
        for pos, i in enumerate(core_idx):
            contrasts_out[mkey][PRIMARY_CONTRASTS[i][0]]["p_holm_core3"] = core_holm[pos]

        print(f"\n--- Metric: {mkey} ---")
        for cname, _, _ in PRIMARY_CONTRASTS:
            r = contrasts_out[mkey][cname]
            extra = f" p_holm3={r['p_holm_core3']:.4f}" if "p_holm_core3" in r else ""
            print(
                f"  {cname:<32s}: {r['mean_a']:+.4f} vs {r['mean_b']:+.4f} | "
                f"delta={r['delta']:+.4f} [{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] | "
                f"p1={r['p_one_sided']:.4f}{extra}"
            )

    # Also check STEMFREE_v2 subset specifically for Qwen & BiomedBERT!
    stemfree_contrasts: Dict[str, Any] = {}
    print(f"\n--- STEMFREE_v2 Subset Only (n={int(stemfree_mask.sum())}, zero INN drug-name stems!) ---")
    for mkey in ("atc_knn10", "qwen_cos", "qwen_cls", "bio_cos", "bio_cls"):
        stemfree_contrasts[mkey] = {}
        for cname, a_name, b_name in PRIMARY_CONTRASTS[:7]:
            r = cluster_paired_test(
                arm_oof_arrays[a_name][mkey][stemfree_mask],
                arm_oof_arrays[b_name][mkey][stemfree_mask],
                clusters[stemfree_mask],
                n_boot=10000,
                seed=2026,
            )
            stemfree_contrasts[mkey][cname] = r
            if cname in ("C1_2DplusR3D_vs_2D", "C2_R3Dfull_vs_GEOM_ABL", "C3_R3Dfull_vs_SIZE_NULL"):
                print(
                    f"  [STEMFREE {mkey:<9s}] {cname:<26s}: {r['mean_a']:+.4f} vs {r['mean_b']:+.4f} | "
                    f"delta={r['delta']:+.4f} [{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] p1={r['p_one_sided']:.4f}"
                )

    full_out = {
        "meta": {
            "n_drugs": N,
            "n_clusters": int(n_clusters),
            "n_stemfree": int(stemfree_mask.sum()),
            "shared_generic_scaffolds_across_folds": shared_scaf_violations,
            "max_test_to_train_ecfp4": float(max_tanimoto_oof.max()),
            "median_test_to_train_ecfp4": float(np.median(max_tanimoto_oof)),
            "p90_test_to_train_ecfp4": float(np.percentile(max_tanimoto_oof, 90)),
            "manifold_dim": D_MANIFOLD,
            "manifold_solver": MANIFOLD_MODE,
            "procrustes_dim": 32,
            "total_elapsed_s": round(time.time() - t0, 2),
        },
        "arms": arm_results,
        "contrasts_all": contrasts_out,
        "contrasts_stemfree": stemfree_contrasts,
    }
    out_path = HERE / "results_r3d_v0_benchmark.json"
    out_path.write_text(json.dumps(full_out, indent=2))
    print("\n" + "=" * 80)
    print(f"BENCHMARK COMPLETE in {full_out['meta']['total_elapsed_s']}s -> {out_path}")


if __name__ == "__main__":
    run_benchmark()

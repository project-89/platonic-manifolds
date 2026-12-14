#!/usr/bin/env python3
"""
E6 Part 1 & Part 2 (100% offline CPU):
  Part 1 — Empirical Platonic Hub C* Anatomy:
    Build the exact 5-LLM GPA Platonic Centroid C* on train_shared / val_shared / test_shared,
    then measure its intrinsic geometric & PLM/torus signature:
      - Eigenvalue spectrum & participation ratio (effective dimension)
      - Cosine k-NN coupling graph Fiedler gap lambda_2 & dominant eigengap cluster count m
      - Local vs global phase alignment (v3 multi-cluster signature)
      - Toroidal winding / PCA-3 torus fit & residual shell concentration
  Part 2 — Zero-NN Analytical PLM Manifold <-> Empirical Platonic Hub C* Alignment:
    Compare ALL strictly-redacted zero-NN manifolds (WD strict, Wiki redacted, Fused strict,
    Pure-physics Lohe ODE from RANDOM phases, Lohe ODE from spectral init, Dressed PLM Torus)
    against C* and each individual 8B LLM on STRICTLY HELD-OUT test_shared entities:
      - Centered Linear CKA (permutation p-value)
      - Pairwise Gram-matrix Spearman & Pearson correlation (proving Gram rigidity!)
      - Out-of-sample Orthogonal Procrustes cosine similarity (fit strictly on train_shared!)
      - Nearest-neighbor retrieval accuracy in rotated hub space (Top-1 / Top-5 / Top-10)
      - Side-by-side comparison vs frozen neural embedders (bge_large, e5_large) & Haar random null!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))


def row_l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, eps)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    denom = math.sqrt(max(hsic_xx * hsic_yy, 1e-24))
    return hsic_xy / denom


def gram_correlations(X: np.ndarray, Y: np.ndarray) -> Tuple[float, float]:
    Xn = row_l2_normalize(X - X.mean(axis=0, keepdims=True))
    Yn = row_l2_normalize(Y - Y.mean(axis=0, keepdims=True))
    Gx = Xn @ Xn.T
    Gy = Yn @ Yn.T
    iu = np.triu_indices(Gx.shape[0], k=1)
    vx, vy = Gx[iu], Gy[iu]
    pear = float(np.corrcoef(vx, vy)[0, 1])
    spear = float(spearmanr(vx, vy).statistic)
    return pear, spear


def fit_procrustes_partial_isometry(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    D: int | None = None,
) -> Dict[str, Any]:
    """Closed-form centered SVD + Orthogonal Procrustes partial isometry (matches E1-E5)."""
    mu_x = X_tr.mean(axis=0, keepdims=True)
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    # Thin SVD basis on train
    _, sx, vtx = np.linalg.svd(Xc, full_matrices=False)
    _, sy, vty = np.linalg.svd(Yc, full_matrices=False)
    max_d = min(Xc.shape[0] - 1, Xc.shape[1], Yc.shape[1], len(sx), len(sy))
    d_eff = max_d if D is None else min(D, max_d)
    Bx = vtx[:d_eff].T  # (dx, d_eff)
    By = vty[:d_eff].T  # (dy, d_eff)
    Px = Xc @ Bx
    Py = Yc @ By
    U, s, Vt = np.linalg.svd(Px.T @ Py, full_matrices=False)
    R = U @ Vt
    scale = float(np.sum(s) / max(float(np.sum(Px ** 2)), 1e-12))
    return {
        "mu_x": mu_x,
        "mu_y": mu_y,
        "Bx": Bx,
        "By": By,
        "R": R,
        "scale": scale,
        "d_eff": d_eff,
    }


def apply_procrustes(mp: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    Px = (X - mp["mu_x"]) @ mp["Bx"]
    Py_hat = (mp["scale"] * (Px @ mp["R"])) @ mp["By"].T + mp["mu_y"]
    return Py_hat


def build_gpa_hub(
    mats_by_model: Dict[str, np.ndarray],
    train_pos: np.ndarray,
    D_hub: int = 256,
    n_iter: int = 12,
) -> Tuple[np.ndarray, Dict[str, Dict[str, Any]]]:
    """Build 5-LLM GPA Platonic Centroid C* fit strictly on train_pos, projected to all N."""
    models = sorted(mats_by_model.keys())
    # Per-model train PCA basis of dim D_hub
    proj_all: Dict[str, np.ndarray] = {}
    stats: Dict[str, Dict[str, Any]] = {}
    for m in models:
        X = mats_by_model[m].astype(np.float64)
        mu = X[train_pos].mean(axis=0, keepdims=True)
        Xc_tr = X[train_pos] - mu
        _, _, vt = np.linalg.svd(Xc_tr, full_matrices=False)
        d = min(D_hub, vt.shape[0])
        B = vt[:d].T
        P = (X - mu) @ B
        # Frobenius normalize on train so all 5 LLMs enter hub on equal footing
        frob = math.sqrt(float(np.mean(np.sum(P[train_pos] ** 2, axis=1))))
        P = P / max(frob, 1e-12)
        proj_all[m] = P
        stats[m] = {"mu": mu, "B": B, "frob": frob}

    # Initialize hub at first model
    H_tr = proj_all[models[0]][train_pos].copy()
    rots: Dict[str, np.ndarray] = {m: np.eye(H_tr.shape[1]) for m in models}
    for _ in range(n_iter):
        aligned_tr = []
        for m in models:
            U, _, Vt = np.linalg.svd(proj_all[m][train_pos].T @ H_tr, full_matrices=False)
            R = U @ Vt
            rots[m] = R
            aligned_tr.append(proj_all[m][train_pos] @ R)
        H_new = np.mean(aligned_tr, axis=0)
        # Re-normalize scale
        H_new /= max(math.sqrt(float(np.mean(np.sum(H_new ** 2, axis=1)))), 1e-12)
        if np.linalg.norm(H_new - H_tr) / max(np.linalg.norm(H_tr), 1e-12) < 1e-7:
            H_tr = H_new
            break
        H_tr = H_new

    C_all = np.mean([proj_all[m] @ rots[m] for m in models], axis=0)
    for m in models:
        stats[m]["R_to_hub"] = rots[m]
    return C_all, stats


def analyze_platonic_hub_anatomy(
    C: np.ndarray,
    domains: List[str],
    entity_types: List[str],
    knn_k: int = 30,
) -> Dict[str, Any]:
    """Run PLM / spectral / torus / shell anatomy diagnostics directly on empirical Platonic Centroid C*."""
    N, D = C.shape
    Cc = C - C.mean(axis=0, keepdims=True)
    # 1. Covariance spectrum & Participation Ratio
    svals = np.linalg.svd(Cc, compute_uv=False)
    eigs = svals ** 2
    p = eigs / np.sum(eigs)
    pr = float(1.0 / np.sum(p ** 2))
    cum = np.cumsum(p)
    d50 = int(np.searchsorted(cum, 0.50) + 1)
    d80 = int(np.searchsorted(cum, 0.80) + 1)
    d90 = int(np.searchsorted(cum, 0.90) + 1)

    # 2. Shell concentration (CV of centered norms)
    norms = np.linalg.norm(Cc, axis=1)
    shell_cv = float(norms.std() / max(norms.mean(), 1e-12))

    # 3. Cosine k-NN coupling graph of C* -> Fiedler gap & PLM cluster count m
    Cn = row_l2_normalize(Cc)
    S = np.maximum(Cn @ Cn.T, 0.0)
    np.fill_diagonal(S, 0.0)
    mask = np.zeros_like(S, dtype=bool)
    idx = np.argpartition(-S, kth=min(knn_k, N - 2), axis=1)[:, : min(knn_k, N - 2)]
    mask[np.arange(N)[:, None], idx] = True
    mask = mask | mask.T
    W = np.where(mask, S, 0.0)
    deg = W.sum(axis=1)
    inv_sq = np.where(deg > 1e-12, 1.0 / np.sqrt(deg), 0.0)
    Kt = (W * inv_sq[:, None]) * inv_sq[None, :]
    Kt = 0.5 * (Kt + Kt.T)
    evals = np.sort(eigsh(Kt, k=min(24, N - 2), which="LA", return_eigenvectors=False))[::-1]
    lap = 1.0 - evals
    gaps = np.diff(lap)
    best_m = int(np.argmax(gaps[1:18]) + 2)

    # 4. v3 Multi-Cluster PLM signature: local k-NN phase coherence vs global order parameter R^2
    I_local = float(np.sum(W * (Cn @ Cn.T)) / max(float(W.sum()), 1e-12))
    R_global = float(np.linalg.norm(Cn.mean(axis=0)))
    # Domain & entity-type intra-cluster vs inter-cluster alignment
    dom_arr = np.array(domains)
    et_arr = np.array(entity_types)
    same_dom = dom_arr[:, None] == dom_arr[None, :]
    np.fill_diagonal(same_dom, False)
    diff_dom = ~same_dom
    np.fill_diagonal(diff_dom, False)
    cos_mat = Cn @ Cn.T
    intra_dom = float(cos_mat[same_dom].mean())
    inter_dom = float(cos_mat[diff_dom].mean())

    same_et = et_arr[:, None] == et_arr[None, :]
    np.fill_diagonal(same_et, False)
    diff_et = ~same_et
    np.fill_diagonal(diff_et, False)
    intra_et = float(cos_mat[same_et].mean())
    inter_et = float(cos_mat[diff_et].mean())

    # 5. Torus fit on leading 3 modes (ordered by angle around principal circle)
    # Only this legacy E6 diagnostic needs the external torus helpers.
    from coherence_lattice.plm import torus_angles_from_pca3, winding_numbers

    phi, theta, R_hat, r_hat = torus_angles_from_pca3(Cn)
    # Sort by phi to check smooth circular/toroidal structure
    ord_phi = np.argsort(phi)
    w_phi, w_theta, r2_phi, r2_theta = winding_numbers(phi[ord_phi], theta[ord_phi])

    return {
        "N": N,
        "D": D,
        "participation_ratio": round(pr, 2),
        "dim_50pct_var": d50,
        "dim_80pct_var": d80,
        "dim_90pct_var": d90,
        "top_10_var_frac": [round(float(x), 4) for x in p[:10]],
        "shell_norm_cv": round(shell_cv, 4),
        "fiedler_lambda2": round(float(lap[1]), 5),
        "laplacian_evals_top12": [round(float(x), 5) for x in lap[:12]],
        "dominant_eigengap_m_clusters": best_m,
        "v3_I_local_knn": round(I_local, 4),
        "v3_R_global": round(R_global, 4),
        "v3_spread": round(I_local - R_global ** 2, 4),
        "intra_domain_cos": round(intra_dom, 4),
        "inter_domain_cos": round(inter_dom, 4),
        "intra_entity_type_cos": round(intra_et, 4),
        "inter_entity_type_cos": round(inter_et, 4),
        "pca3_torus_R_over_r": round(float(R_hat / max(r_hat, 1e-9)), 3),
        "pca3_torus_phi_r2": round(float(r2_phi), 4),
    }


def eval_alignment(
    Z: np.ndarray,
    C_target: np.ndarray,
    tr_pos: np.ndarray,
    va_pos: np.ndarray,
    te_pos: np.ndarray,
    dims_grid: List[int] = [32, 64, 96, 128, 192, 256],
    n_perm: int = 200,
) -> Dict[str, Any]:
    """Zero-leakage evaluation: tune D on val_pos, report held-out metrics on te_pos."""
    Z64 = Z.astype(np.float64)
    C64 = C_target.astype(np.float64)

    # 1. Representation-level (rotation-invariant) CKA & Gram correlation directly on test_pos
    cka_te = linear_cka(Z64[te_pos], C64[te_pos])
    pear_te, spear_te = gram_correlations(Z64[te_pos], C64[te_pos])
    # Permutation null for CKA on test_pos
    rng = np.random.default_rng(7)
    perm_ckas = []
    for _ in range(n_perm):
        perm = rng.permutation(len(te_pos))
        perm_ckas.append(linear_cka(Z64[te_pos][perm], C64[te_pos]))
    p_cka = float((1 + sum(1 for x in perm_ckas if x >= cka_te)) / (n_perm + 1))

    # 2. Tune Procrustes subspace D on val_pos (zero test leakage)
    best_D = dims_grid[0]
    best_val_cos = -1e9
    for d in dims_grid:
        if d > min(Z64.shape[1], C64.shape[1], len(tr_pos) - 1):
            continue
        mp = fit_procrustes_partial_isometry(Z64[tr_pos], C64[tr_pos], D=d)
        pred_va = apply_procrustes(mp, Z64[va_pos])
        c_va = float(np.mean(np.sum(row_l2_normalize(pred_va) * row_l2_normalize(C64[va_pos]), axis=1)))
        if c_va > best_val_cos:
            best_val_cos = c_va
            best_D = d

    # 3. Fit with best_D on train_pos and test ONCE on te_pos
    mp = fit_procrustes_partial_isometry(Z64[tr_pos], C64[tr_pos], D=best_D)
    pred_te = apply_procrustes(mp, Z64[te_pos])
    pred_n = row_l2_normalize(pred_te)
    true_n = row_l2_normalize(C64[te_pos])
    cos_te = float(np.mean(np.sum(pred_n * true_n, axis=1)))

    # Nearest-neighbor retrieval in C* space across all 388 test entities!
    sim = pred_n @ true_n.T  # (N_te, N_te)
    ranks = np.argsort(-sim, axis=1)
    true_idx = np.arange(len(te_pos))[:, None]
    pos = np.argwhere(ranks == true_idx)[:, 1]
    top1 = float(np.mean(pos == 0))
    top5 = float(np.mean(pos < 5))
    top10 = float(np.mean(pos < 10))
    mrr = float(np.mean(1.0 / (pos + 1.0)))

    return {
        "best_D_val": best_D,
        "val_cos": round(best_val_cos, 4),
        "test_CKA": round(cka_te, 4),
        "test_CKA_perm_mean": round(float(np.mean(perm_ckas)), 4),
        "test_CKA_p": round(p_cka, 5),
        "test_gram_pearson": round(pear_te, 4),
        "test_gram_spearman": round(spear_te, 4),
        "test_procrustes_cos": round(cos_te, 4),
        "test_NN_top1": round(top1, 4),
        "test_NN_top5": round(top5, 4),
        "test_NN_top10": round(top10, 4),
        "test_NN_MRR": round(mrr, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default=str(
            Path(__file__).resolve().parent.parent
            / "platonic_centroid_causal/results/clean_dataset.json"
        ),
    )
    ap.add_argument(
        "--entity-ids",
        default=str(Path(__file__).resolve().parent / "e6_entity_ids.json"),
    )
    ap.add_argument(
        "--cache-dir",
        default=str(Path(__file__).resolve().parent / "cache"),
    )
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    ds = json.load(open(args.dataset))
    items = ds["items"]
    id_info = json.load(open(args.entity_ids))

    act = np.load(cache / "e6_canonical_activations.npz")
    znn = np.load(cache / "zero_nn_manifolds.npz")
    eval_ids = act["eval_ids"].tolist()
    assert eval_ids == znn["eval_ids"].tolist(), "eval_ids mismatch!"
    id_to_pos = {eid: p for p, eid in enumerate(eval_ids)}

    tr_pos = np.array([id_to_pos[i] for i in id_info["train_shared"]], dtype=np.int64)
    va_pos = np.array([id_to_pos[i] for i in id_info["val_shared"]], dtype=np.int64)
    te_pos = np.array([id_to_pos[i] for i in id_info["test_shared"]], dtype=np.int64)
    shared_all = np.concatenate([tr_pos, va_pos, te_pos])

    llm_mats = {}
    for k in act.files:
        if k.startswith("H_"):
            llm_mats[k] = act[k]

    print(f"Building 5-LLM empirical Platonic Centroid C* (train={len(tr_pos)}, val={len(va_pos)}, test={len(te_pos)})...", flush=True)
    C_star, _ = build_gpa_hub(llm_mats, tr_pos, D_hub=256)

    domains_sh = [items[eval_ids[p]]["domain"] for p in shared_all]
    et_sh = [items[eval_ids[p]]["entity_type"] for p in shared_all]
    anatomy = analyze_platonic_hub_anatomy(C_star[shared_all], domains_sh, et_sh)
    print("\n=== PART 1: EMPIRICAL PLATONIC HUB C* ANATOMY ===")
    print(json.dumps(anatomy, indent=2))

    # Candidates: ALL Zero-NN analytical manifolds + Neural embedder benchmarks + Haar random null
    candidates: Dict[str, np.ndarray] = {
        "ZERO_NN__wd_strict_spec": znn["Z_wd_strict_spec"],
        "ZERO_NN__wiki_redacted_spec": znn["Z_wiki_red_spec"],
        "ZERO_NN__fused_strict_spec_t0": znn["Z_fused_strict_spec_t0"],
        "ZERO_NN__fused_strict_spec_t05": znn["Z_fused_strict_spec"],
        "ZERO_NN__fused_strict_spec_t1": znn["Z_fused_strict_spec_t1"],
        "ZERO_NN__lohe_ODE_randinit": znn["Z_fused_lohe_randinit"],
        "ZERO_NN__lohe_ODE_specinit": znn["Z_fused_lohe_specinit"],
        "ZERO_NN__plm_torus_Tk": znn["Z_fused_plm_torus"],
        "DIAG_ZERO_NN__fused_unredacted": znn["Z_fused_unredacted_spec"],
        "NULL__haar_random": znn["Z_random_null"],
    }
    for k in sorted(act.files):
        if k.startswith("emb_"):
            candidates[f"NEURAL_REF__{k}"] = act[k]

    print("\n=== PART 2: HELD-OUT ALIGNMENT TO 5-LLM PLATONIC CENTROID C* (N_test=388) ===")
    print(f"{'Manifold':<36} {'D*':>4} {'CKA':>6} {'Gram_r':>7} {'Gram_ρ':>7} {'ProcCos':>8} {'Top1':>6} {'Top5':>6} {'Top10':>6} {'MRR':>6}")
    print("-" * 102)
    results_hub: Dict[str, Any] = {}
    for name, Z in candidates.items():
        res = eval_alignment(Z, C_star, tr_pos, va_pos, te_pos)
        results_hub[name] = res
        print(
            f"{name:<36} {res['best_D_val']:>4} {res['test_CKA']:>6.4f} "
            f"{res['test_gram_pearson']:>7.4f} {res['test_gram_spearman']:>7.4f} "
            f"{res['test_procrustes_cos']:>8.4f} {res['test_NN_top1']:>6.3f} "
            f"{res['test_NN_top5']:>6.3f} {res['test_NN_top10']:>6.3f} {res['test_NN_MRR']:>6.4f}",
            flush=True,
        )

    # Also evaluate against Llama-3.1-8B L7 specifically
    llama_key = [k for k in llm_mats if "llama3_8b" in k][0]
    results_llama: Dict[str, Any] = {}
    print(f"\n=== HELD-OUT ALIGNMENT DIRECTLY TO {llama_key} (N_test=388) ===")
    for name in [
        "ZERO_NN__wd_strict_spec",
        "ZERO_NN__wiki_redacted_spec",
        "ZERO_NN__fused_strict_spec_t05",
        "ZERO_NN__lohe_ODE_randinit",
        "ZERO_NN__lohe_ODE_specinit",
        "ZERO_NN__plm_torus_Tk",
        "DIAG_ZERO_NN__fused_unredacted",
        "NULL__haar_random",
    ]:
        res = eval_alignment(candidates[name], llm_mats[llama_key], tr_pos, va_pos, te_pos)
        results_llama[name] = res
        print(
            f"{name:<36} {res['best_D_val']:>4} {res['test_CKA']:>6.4f} "
            f"{res['test_gram_pearson']:>7.4f} {res['test_gram_spearman']:>7.4f} "
            f"{res['test_procrustes_cos']:>8.4f} {res['test_NN_top1']:>6.3f} "
            f"{res['test_NN_top5']:>6.3f} {res['test_NN_top10']:>6.3f} {res['test_NN_MRR']:>6.4f}",
            flush=True,
        )

    out_path = cache.parent / "e6_geometry_and_anatomy_results.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "hub_anatomy": anatomy,
                "alignment_to_platonic_hub_Cstar": results_hub,
                "alignment_to_llama3_8b": results_llama,
            },
            f,
            indent=2,
        )
    print(f"\nSaved E6 Part 1 & 2 results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

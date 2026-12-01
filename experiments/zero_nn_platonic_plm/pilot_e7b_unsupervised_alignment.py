#!/usr/bin/env python3
"""
Offline Pilot E7b: Minimal-Anchor & ZERO-ANCHOR Unsupervised Alignment (Z_math -> 5 Live LLMs)
===============================================================================================
Zero GPU. Tests how few paired anchors are needed to find the orthogonal compass rotation
R: Z_math -> H_LLM across all 5 cached flagship LLMs!
  1. Anchor scaling curve: N_anc in {900, 256, 128, 64, 32, 16} comparing:
     - Raw Procrustes SVD on N_anc anchors
     - Anchor-Constrained CSLS-ICP (using remaining unpaired entities from train_shared!)
  2. TRUE ZERO-ANCHOR (N_anc = 0) UNSUPERVISED ALIGNMENT:
     - Pure Sinkhorn Entropic Gromov-Wasserstein (GW) on 900x900 pairwise cosine-distance matrices
       of Z_math and H_LLM (ZERO paired entity labels! ZERO domain labels!), followed by
       Procrustes SVD on the GW transport coupling + pure unsupervised CSLS-ICP refinement!
     - Evaluated strictly on held-out test_shared (388 unseen entities) via ProcCos, Top-1, Top-10,
       and SameObjTop1!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "platonic_centroid_causal"))
import run_platonic_centroid_causal as study  # type: ignore


def l2_norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def pca_whiten_sphere(X: np.ndarray, D: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center, project onto top-D PCA basis (fit on X), L2-normalize rows."""
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    V = vt[:D].T
    U = l2_norm(Xc @ V)
    return U, mu.ravel(), V


def eval_rot_alignment(
    Z_tr: np.ndarray, H_tr: np.ndarray, Z_te: np.ndarray, H_te: np.ndarray,
    R_D: np.ndarray, mu_Z: np.ndarray, V_Z: np.ndarray, mu_H: np.ndarray, V_H: np.ndarray,
) -> Dict[str, float]:
    """Evaluate rotation R_D mapping centered PCA-sphere Z -> centered PCA-sphere H on held-out test."""
    A_te = l2_norm((Z_te - mu_Z[None, :]) @ V_Z)
    B_te = l2_norm((H_te - mu_H[None, :]) @ V_H)
    pred = l2_norm(A_te @ R_D.T)
    cos = np.sum(pred * B_te, axis=1)
    sim = pred @ B_te.T
    ranks = np.sum(sim > np.diag(sim)[:, None], axis=1) + 1
    return {
        "cos": round(float(cos.mean()), 4),
        "top1": round(float(np.mean(ranks == 1)), 4),
        "top10": round(float(np.mean(ranks <= 10)), 4),
    }


def csls_icp_unsupervised(
    A_all: np.ndarray,
    B_all: np.ndarray,
    R_init: np.ndarray,
    n_steps: int = 40,
    k: int = 10,
    dt: float = 0.5,
) -> np.ndarray:
    """Pure unsupervised CSLS-ICP Procrustes refinement on L2-normalized spheres (ZERO anchors!)."""
    R = R_init.copy()
    for _ in range(n_steps):
        X = l2_norm(A_all @ R.T)
        S = X @ B_all.T  # (N, N)
        # Mutual CSLS score
        r_x = np.sort(S, axis=1)[:, -k:].mean(axis=1)
        r_y = np.sort(S, axis=0)[-k:, :].mean(axis=0)
        C = 2.0 * S - r_x[:, None] - r_y[None, :]
        nn = np.argmax(C, axis=1)
        # Keep top 75% mutual / highest-confidence matches to suppress noisy pairs
        best_c = C[np.arange(len(A_all)), nn]
        keep = best_c >= np.quantile(best_c, 0.25)
        M = B_all[nn[keep]].T @ A_all[keep]
        u, _, vt = np.linalg.svd(M, full_matrices=False)
        R_tgt = u @ vt
        # Smooth geodesic/matrix blend via polar projection
        R_blend = (1.0 - dt) * R + dt * R_tgt
        u2, _, vt2 = np.linalg.svd(R_blend, full_matrices=False)
        R = u2 @ vt2
    return R


def sinkhorn_entropic_gw(
    C1: np.ndarray,
    C2: np.ndarray,
    eps: float = 0.02,
    n_outer: int = 35,
    n_sinkhorn: int = 25,
    T_init: np.ndarray | None = None,
) -> np.ndarray:
    """
    Pure NumPy Entropic Gromov-Wasserstein (Peyré et al. 2016) between N x N relational
    distance/similarity matrices C1 and C2. ZERO labels, ZERO paired anchors!
    """
    N = C1.shape[0]
    p = np.full(N, 1.0 / N, dtype=np.float64)
    T = (np.outer(p, p) if T_init is None else T_init.copy())
    c1_sq = (C1 ** 2) @ p
    c2_sq = (C2 ** 2) @ p
    const_C = c1_sq[:, None] + c2_sq[None, :]

    for _ in range(n_outer):
        L = const_C - 2.0 * (C1 @ T @ C2.T)
        L = L - L.min()
        K = np.exp(-L / max(eps, 1e-6))
        u = np.ones(N, dtype=np.float64)
        for _ in range(n_sinkhorn):
            v = p / np.maximum(K.T @ u, 1e-30)
            u = p / np.maximum(K @ v, 1e-30)
        T_new = (u[:, None] * K) * v[None, :]
        if np.linalg.norm(T_new - T, ord=1) < 1e-5:
            T = T_new
            break
        T = T_new
    return T


def unsupervised_gw_rotation(
    A_tr: np.ndarray,
    B_tr: np.ndarray,
    D_gw: int = 24,
    eps_grid: Tuple[float, ...] = (0.01, 0.02, 0.05),
) -> Tuple[np.ndarray, float]:
    """
    True ZERO-ANCHOR unsupervised rotation finder:
      1. Build relational geometry matrices C1 = 1 - A_tr @ A_tr.T, C2 = 1 - B_tr @ B_tr.T
         (using top D_gw principal coordinates for clean global geometry, plus full D for ICP!).
      2. Try multi-start GW initializations (uniform + spectral sign flips on top-4 PCs)
         and pick the transport plan with the LOWEST unsupervised GW distortion (ZERO labels!).
      3. Extract initial orthogonal R_0 from T, then run pure unsupervised CSLS-ICP on full D!
    """
    A_low = l2_norm(A_tr[:, :D_gw])
    B_low = l2_norm(B_tr[:, :D_gw])
    C1 = 1.0 - A_low @ A_low.T
    C2 = 1.0 - B_low @ B_low.T
    # Normalize distances to [0, 1] scale
    C1 = C1 / max(float(C1.std()), 1e-8)
    C2 = C2 / max(float(C2.std()), 1e-8)

    N = len(A_tr)
    p = np.full(N, 1.0 / N)
    # Build 16 spectral sign-flip starts on top-4 PCs (classic unsupervised spectral symmetry breaking!)
    inits = [np.outer(p, p)]
    for bits in range(16):
        signs = np.array([1.0 if ((bits >> b) & 1) == 0 else -1.0 for b in range(4)])
        S4 = (A_tr[:, :4] * signs[None, :]) @ B_tr[:, :4].T
        S4 = S4 - S4.max()
        T0 = np.exp(S4 / 0.15)
        T0 = T0 / T0.sum()
        inits.append(T0)

    best_score = -1e9
    best_R = np.eye(A_tr.shape[1])

    # Unsupervised selection criterion: mean mutual CSLS cosine after ICP (100% UNSUPERVISED — ZERO LABELS!)
    for eps in eps_grid:
        # Evaluate top 5 distinct starts cleanly (uniform + 4 sign starts at eps=0.02, or all 16 at eps=0.02)
        cand_inits = inits if eps == 0.02 else inits[:1]
        for T0 in cand_inits:
            T = sinkhorn_entropic_gw(C1, C2, eps=eps, n_outer=25, n_sinkhorn=20, T_init=T0)
            # Extract orthogonal Procrustes from soft transport plan T: max Tr(R A^T T B)
            M = B_tr.T @ (T.T @ A_tr)
            u, _, vt = np.linalg.svd(M, full_matrices=False)
            R0 = u @ vt
            R_ref = csls_icp_unsupervised(A_tr, B_tr, R0, n_steps=30, k=10, dt=0.5)
            # Unsupervised quality score: mean top-1 mutual cosine (NO labels!)
            X = l2_norm(A_tr @ R_ref.T)
            S = X @ B_tr.T
            unsup_obj = float(0.5 * (S.max(axis=1).mean() + S.max(axis=0).mean()))
            if unsup_obj > best_score:
                best_score = unsup_obj
                best_R = R_ref
    return best_R, best_score


def main() -> None:
    ds = json.load(open(ROOT / "cache/v4_unified_dataset.json"))
    items = ds["items"]
    n_tr, n_va, n_leg = ds["n_train"], ds["n_val"], ds["n_legacy_test"]
    znn = np.load(ROOT / "cache/zero_nn_manifolds_v4_frozen.npz")
    act = np.load(ROOT / "cache/e6_canonical_activations.npz")
    eval_ids = act["eval_ids"].tolist()
    eid_to_pos = {eid: pos for pos, eid in enumerate(eval_ids)}
    leg_pos = [eid_to_pos[items[i]["legacy_id"]] for i in range(n_tr + n_va + n_leg)]

    Z_tr_raw = znn["Z_L3_fc_lohe_g20"][:n_tr].astype(np.float64)
    Z_te_raw = znn["Z_L3_fc_lohe_g20"][n_tr + n_va : n_tr + n_va + n_leg].astype(np.float64)
    Z_un_tr = znn["Z_L0_unred_lohe_g10"][:n_tr].astype(np.float64)
    Z_un_te = znn["Z_L0_unred_lohe_g10"][n_tr + n_va : n_tr + n_va + n_leg].astype(np.float64)

    llms = [
        ("llama3_8b", "H_llama3_8b_L7"),
        ("qwen25_7b", "H_qwen25_7b_L8"),
        ("gemma2_9b", "H_gemma2_9b_L12"),
        ("mistral_7b", "H_mistral_7b_L9"),
        ("falcon3_7b", "H_falcon3_7b_L6"),
    ]

    D = 64
    print(f"=== 1. ANCHOR SCALING CURVE (D={D}, Z_L3_fc_lohe_g20 -> 5 LLMs, Held-Out Test N=388) ===")
    A_tr, mu_Z, V_Z = pca_whiten_sphere(Z_tr_raw, D)

    rng = np.random.default_rng(2026)
    perm_tr = rng.permutation(n_tr)

    for n_anc in [900, 256, 128, 64, 32, 16]:
        raw_res, icp_res = [], []
        anc = perm_tr[:n_anc]
        unp = perm_tr[n_anc:]
        for m_name, h_key in llms:
            H_all = act[h_key][leg_pos].astype(np.float64)
            H_tr_raw = H_all[:n_tr]
            H_te_raw = H_all[n_tr + n_va : n_tr + n_va + n_leg]
            B_tr, mu_H, V_H = pca_whiten_sphere(H_tr_raw, D)

            # Raw Procrustes on N_anc anchors
            u, _, vt = np.linalg.svd(B_tr[anc].T @ A_tr[anc], full_matrices=False)
            R_raw = u @ vt
            raw_res.append(eval_rot_alignment(Z_tr_raw, H_tr_raw, Z_te_raw, H_te_raw, R_raw, mu_Z, V_Z, mu_H, V_H))

            # Anchor-anchored CSLS-ICP (uses remaining unpaired points too!)
            if len(unp) > 0:
                R_icp = R_raw.copy()
                for _ in range(30):
                    X = l2_norm(A_tr[unp] @ R_icp.T)
                    S = X @ B_tr[unp].T
                    r_x = np.sort(S, axis=1)[:, -10:].mean(axis=1)
                    r_y = np.sort(S, axis=0)[-10:, :].mean(axis=0)
                    C = 2.0 * S - r_x[:, None] - r_y[None, :]
                    nn = np.argmax(C, axis=1)
                    M = 2.0 * (B_tr[anc].T @ A_tr[anc]) + (B_tr[unp[nn]].T @ A_tr[unp])
                    u2, _, vt2 = np.linalg.svd(M, full_matrices=False)
                    R_icp = u2 @ vt2
                icp_res.append(eval_rot_alignment(Z_tr_raw, H_tr_raw, Z_te_raw, H_te_raw, R_icp, mu_Z, V_Z, mu_H, V_H))
            else:
                icp_res.append(raw_res[-1])

        print(
            f"  N_anc={n_anc:3d} | RAW: cos={np.mean([x['cos'] for x in raw_res]):.3f} top1={np.mean([x['top1'] for x in raw_res]):.3f} top10={np.mean([x['top10'] for x in raw_res]):.3f} "
            f"| +CSLS-ICP: cos={np.mean([x['cos'] for x in icp_res]):.3f} top1={np.mean([x['top1'] for x in icp_res]):.3f} top10={np.mean([x['top10'] for x in icp_res]):.3f}"
        )

    print(f"\n=== 2. TRUE ZERO-ANCHOR (N_anc = 0!!) UNSUPERVISED GROMOV-WASSERSTEIN + CSLS-ICP (D={D}) ===")
    for label, Ztr_use, Zte_use in [("L3_failclosed_g20", Z_tr_raw, Z_te_raw), ("L0_unredacted_g10", Z_un_tr, Z_un_te)]:
        A_u, mu_Zu, V_Zu = pca_whiten_sphere(Ztr_use, D)
        print(f"\n  --- Manifold: {label} (ZERO PAIRED ANCHORS!) ---")
        for m_name, h_key in llms:
            H_all = act[h_key][leg_pos].astype(np.float64)
            H_tr_raw = H_all[:n_tr]
            H_te_raw = H_all[n_tr + n_va : n_tr + n_va + n_leg]
            B_u, mu_Hu, V_Hu = pca_whiten_sphere(H_tr_raw, D)

            # Supervised upper bound at D=64 for reference
            u_sup, _, vt_sup = np.linalg.svd(B_u.T @ A_u, full_matrices=False)
            sup = eval_rot_alignment(Ztr_use, H_tr_raw, Zte_use, H_te_raw, u_sup @ vt_sup, mu_Zu, V_Zu, mu_Hu, V_Hu)

            # ZERO-ANCHOR GW + CSLS-ICP
            R_zero, unsup_obj = unsupervised_gw_rotation(A_u, B_u, D_gw=24)
            z0 = eval_rot_alignment(Ztr_use, H_tr_raw, Zte_use, H_te_raw, R_zero, mu_Zu, V_Zu, mu_Hu, V_Hu)
            print(
                f"    {m_name:12s} | ZERO-ANCHOR: cos={z0['cos']:+.3f} top1={z0['top1']:.3f} top10={z0['top10']:.3f} (unsup={unsup_obj:.3f}) "
                f"| 900-anchor ref: cos={sup['cos']:+.3f} top1={sup['top1']:.3f} top10={sup['top10']:.3f}"
            )


if __name__ == "__main__":
    main()

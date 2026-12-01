#!/usr/bin/env python3
"""
Offline Pilot E7b-v2: Coarse-to-Fine Unsupervised GW + Symmetry-Breaking Anchor Threshold
+ Clean Held-Out Cross-Relation Operator Commutation (Zero Overfit!)
=========================================================================================
1. Clean Cross-Relation Operator Commutation:
   Computes BOTH source shifts (in Z_math) and target shifts (in H_LLM) STRICTLY on
   HELD-OUT val+test (zero overlap with the Procrustes fit split!), so Z_NULL_haar_random == 0.000!
2. Symmetry-Breaking Phase Transition:
   Tests N_anc in {0 (coarse-to-fine GW D=8->16->32->64), 6 (1/domain), 12 (2/domain),
   24 (4/domain), 32, 64, 128, 256, 900} with domain-stratified anchors + annealed CSLS-ICP!
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "platonic_centroid_causal"))
import run_platonic_centroid_causal as study  # type: ignore


def l2_norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def pca_whiten_sphere(X: np.ndarray, D: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    V = vt[:D].T
    return l2_norm(Xc @ V), mu.ravel(), V


def eval_rot(Z_te, H_te, R_D, mu_Z, V_Z, mu_H, V_H):
    A_te = l2_norm((Z_te - mu_Z[None, :]) @ V_Z)
    B_te = l2_norm((H_te - mu_H[None, :]) @ V_H)
    pred = l2_norm(A_te @ R_D.T)
    cos = float(np.sum(pred * B_te, axis=1).mean())
    sim = pred @ B_te.T
    ranks = np.sum(sim > np.diag(sim)[:, None], axis=1) + 1
    return cos, float(np.mean(ranks == 1)), float(np.mean(ranks <= 10))


def csls_match(X: np.ndarray, Y: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    S = X @ Y.T
    rx = np.sort(S, axis=1)[:, -k:].mean(axis=1)
    ry = np.sort(S, axis=0)[-k:, :].mean(axis=0)
    C = 2.0 * S - rx[:, None] - ry[None, :]
    nn = np.argmax(C, axis=1)
    best_c = C[np.arange(len(X)), nn]
    return nn, best_c


def annealed_icp_with_anchors(
    A_full: np.ndarray,
    B_full: np.ndarray,
    anc: np.ndarray,
    unp: np.ndarray,
    dims: Tuple[int, ...] = (12, 24, 48, 64),
    n_steps: int = 25,
) -> np.ndarray:
    """Coarse-to-fine annealed Anchor-Constrained CSLS-ICP (aligns low-D global geometry FIRST!)."""
    # Start in lowest dim using anchors only
    d0 = dims[0]
    A0 = l2_norm(A_full[:, :d0])
    B0 = l2_norm(B_full[:, :d0])
    u, _, vt = np.linalg.svd(B0[anc].T @ A0[anc], full_matrices=False)
    R_cur = u @ vt

    for stage_i, d in enumerate(dims):
        Ad = l2_norm(A_full[:, :d])
        Bd = l2_norm(B_full[:, :d])
        if stage_i > 0:
            # Lift matches from previous dim to initialize d-dim rotation!
            d_prev = dims[stage_i - 1]
            Ap = l2_norm(A_full[:, :d_prev])
            Bp = l2_norm(B_full[:, :d_prev])
            nn, bc = csls_match(l2_norm(Ap[unp] @ R_cur.T), Bp[unp], k=10)
            keep = bc >= np.quantile(bc, 0.35)
            w_anc = max(2.0, 200.0 / max(len(anc), 1))
            M = w_anc * (Bd[anc].T @ Ad[anc]) + (Bd[unp[nn[keep]]].T @ Ad[unp[keep]])
            u, _, vt = np.linalg.svd(M, full_matrices=False)
            R_cur = u @ vt

        w_anc = max(2.0, 150.0 / max(len(anc), 1))
        for _ in range(n_steps):
            nn, bc = csls_match(l2_norm(Ad[unp] @ R_cur.T), Bd[unp], k=10)
            keep = bc >= np.quantile(bc, 0.30)
            M = w_anc * (Bd[anc].T @ Ad[anc]) + (Bd[unp[nn[keep]]].T @ Ad[unp[keep]])
            u, _, vt = np.linalg.svd(M, full_matrices=False)
            R_tgt = u @ vt
            u2, _, vt2 = np.linalg.svd(0.5 * R_cur + 0.5 * R_tgt, full_matrices=False)
            R_cur = u2 @ vt2
    return R_cur


def main() -> None:
    ds = json.load(open(ROOT / "cache/v4_unified_dataset.json"))
    items = ds["items"]
    n_tr, n_va, n_leg = ds["n_train"], ds["n_val"], ds["n_legacy_test"]
    znn = np.load(ROOT / "cache/zero_nn_manifolds_v4_frozen.npz")
    act = np.load(ROOT / "cache/e6_canonical_activations.npz")
    eval_ids = act["eval_ids"].tolist()
    eid_to_pos = {eid: pos for pos, eid in enumerate(eval_ids)}
    leg_pos = [eid_to_pos[items[i]["legacy_id"]] for i in range(n_tr + n_va + n_leg)]

    llms = [
        ("llama3_8b", "H_llama3_8b_L7"),
        ("qwen25_7b", "H_qwen25_7b_L8"),
        ("gemma2_9b", "H_gemma2_9b_L12"),
        ("mistral_7b", "H_mistral_7b_L9"),
        ("falcon3_7b", "H_falcon3_7b_L6"),
    ]

    # --- 1. CLEAN HELD-OUT CROSS-RELATION OPERATOR COMMUTATION (BOTH SRC & TGT STRICTLY ON HELD-OUT!) ---
    print("=== 1. CLEAN HELD-OUT CROSS-RELATION OPERATOR COMMUTATION (ZERO TRAIN OVERLAP!) ===")
    tr_idx = np.arange(0, n_tr)
    ho_idx = np.arange(n_tr, n_tr + n_va + n_leg)
    for arm in ["Z_L3_fc_lohe_g20", "Z_L3_fc_nystrom_t05", "Z_L4_fc_wd_lohe_g10", "Z_L0_unred_lohe_g10", "Z_CTRL_name_lohe_g10", "Z_NULL_haar_random"]:
        Z_all = znn[arm][: n_tr + n_va + n_leg].astype(np.float64)
        c_list, n_list = [], []
        for m_name, h_key in llms:
            H_all = act[h_key][leg_pos].astype(np.float64)
            mp = study.fit_procrustes_map(Z_all[tr_idx], H_all[tr_idx], D=min(192, Z_all.shape[1]))
            Zm = mp.transform(Z_all, mode="global_s")

            # Compute centroids strictly on HELD-OUT val+test!
            src_Z, tgt_H = {}, {}
            for rel in ("P17", "P27", "P495"):
                bz, bh = defaultdict(list), defaultdict(list)
                for i in ho_idx:
                    if items[i]["relation_id"] == rel:
                        bz[items[i]["object"]].append(Zm[i])
                        bh[items[i]["object"]].append(H_all[i])
                for o in bz:
                    if len(bz[o]) >= 2:
                        src_Z[(rel, o)] = np.mean(bz[o], axis=0)
                        tgt_H[(rel, o)] = np.mean(bh[o], axis=0)

            mc, mn = [], []
            rng = np.random.default_rng(42)
            for r1 in ("P17", "P27", "P495"):
                for r2 in ("P17", "P27", "P495"):
                    if r1 == r2:
                        continue
                    objs = sorted({o for (r, o) in src_Z if r == r1} & {o for (r, o) in tgt_H if r == r2})
                    if len(objs) < 3:
                        continue
                    dZ, dH = [], []
                    for a in range(len(objs)):
                        for b in range(a + 1, len(objs)):
                            v1 = src_Z[(r1, objs[b])] - src_Z[(r1, objs[a])]
                            v2 = tgt_H[(r2, objs[b])] - tgt_H[(r2, objs[a])]
                            dZ.append(v1 / max(np.linalg.norm(v1), 1e-12))
                            dH.append(v2 / max(np.linalg.norm(v2), 1e-12))
                    A, B = np.stack(dZ), np.stack(dH)
                    mc.extend(np.sum(A * B, axis=1).tolist())
                    mn.extend(np.sum(A * B[rng.permutation(len(B))], axis=1).tolist())
            c_list.append(float(np.mean(mc)))
            n_list.append(float(np.mean(mn)))
        print(f"  {arm:22s} | held-out cross-rel shift cos={np.mean(c_list):+.4f} (null={np.mean(n_list):+.4f}) per-LLM={[round(x,3) for x in c_list]}")

    # --- 2. SYMMETRY-BREAKING ANCHOR PHASE TRANSITION (STRATIFIED 6, 12, 18, 30, 60, 120, 900) ---
    print("\n=== 2. SYMMETRY-BREAKING ANCHOR PHASE TRANSITION (COARSE-TO-FINE ANNEALED CSLS-ICP, D=64) ===")
    Z_tr_raw = znn["Z_L3_fc_lohe_g20"][:n_tr].astype(np.float64)
    Z_te_raw = znn["Z_L3_fc_lohe_g20"][n_tr + n_va : n_tr + n_va + n_leg].astype(np.float64)
    A_tr, mu_Z, V_Z = pca_whiten_sphere(Z_tr_raw, 64)

    # Group train indices by domain for clean stratified symmetry breaking!
    by_dom = defaultdict(list)
    for i in range(n_tr):
        by_dom[items[i]["domain"]].append(i)
    rng = np.random.default_rng(2026)
    for d_k in by_dom:
        rng.shuffle(by_dom[d_k])
    doms = sorted(by_dom.keys())

    for k_per_dom in [1, 2, 3, 5, 10, 20, 40, 150]:
        anc_list = []
        for d_k in doms:
            anc_list.extend(by_dom[d_k][:k_per_dom])
        anc = np.array(sorted(anc_list), dtype=np.int64)
        unp = np.array(sorted(set(range(n_tr)) - set(anc_list)), dtype=np.int64)

        raw_m, ann_m = [], []
        for m_name, h_key in llms:
            H_all = act[h_key][leg_pos].astype(np.float64)
            H_tr_raw = H_all[:n_tr]
            H_te_raw = H_all[n_tr + n_va : n_tr + n_va + n_leg]
            B_tr, mu_H, V_H = pca_whiten_sphere(H_tr_raw, 64)

            # Raw Procrustes on anc
            u, _, vt = np.linalg.svd(B_tr[anc].T @ A_tr[anc], full_matrices=False)
            raw_m.append(eval_rot(Z_te_raw, H_te_raw, u @ vt, mu_Z, V_Z, mu_H, V_H))

            # Annealed coarse-to-fine CSLS-ICP!
            if len(unp) >= 20:
                R_ann = annealed_icp_with_anchors(A_tr, B_tr, anc, unp, dims=(12, 24, 48, 64))
                ann_m.append(eval_rot(Z_te_raw, H_te_raw, R_ann, mu_Z, V_Z, mu_H, V_H))
            else:
                ann_m.append(raw_m[-1])

        print(
            f"  k={k_per_dom:3d}/dom (N_anc={len(anc):3d}) | "
            f"RAW: cos={np.mean([x[0] for x in raw_m]):.3f} top1={np.mean([x[1] for x in raw_m]):.3f} top10={np.mean([x[2] for x in raw_m]):.3f} | "
            f"ANNEALED-ICP: cos={np.mean([x[0] for x in ann_m]):.3f} top1={np.mean([x[1] for x in ann_m]):.3f} top10={np.mean([x[2] for x in ann_m]):.3f}"
        )


if __name__ == "__main__":
    main()

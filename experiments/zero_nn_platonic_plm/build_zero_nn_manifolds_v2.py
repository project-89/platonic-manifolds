#!/usr/bin/env python3
"""
E6 Step 2 (v2 — adds Nematic Liquid-Crystal Lohe ODE + Strict Inductive Nyström):
100% ZERO-NEURAL-NETWORK Analytical PLM / Spectral-Coupling Manifolds.

NO neural networks. NO embeddings. NO SGD. NO backprop.
Pure analytical linear algebra + coupled-oscillator (Lohe / Maier-Saupe liquid-crystal) ODE physics!

Key v2 upgrades (keeping v1 artifacts untouched in zero_nn_manifolds.npz; writes zero_nn_manifolds_v2.npz):
  1. Uses exact dense LAPACK `scipy.linalg.eigh` (~0.6s vs ~60s ARPACK).
  2. Adds **Nematic / Quadrupole Repulsive Liquid-Crystal Lohe ODE** integrated from
     PURE RANDOM HAAR PHASES (ZERO eigensolver, ZERO neural net!):
         dz_i/dt = proj_{T_{z_i} S^(D-1)}( (K_tilde Z)_i - gamma_nem * (Z (Z^T Z / N))_i )
     where C = Z^T Z / N is the nematic order tensor on S^(D-1). Repelling overcrowded
     axes prevents frozen-crystal collapse (PR=2.19) and holds pure Lohe physics natively
     in the multi-PLM liquid-crystal band!
  3. Adds **Strict Inductive Nyström Out-of-Sample Projection** (`Z_fused_strict_inductive_nystrom`):
     computes the Fenichel eigenspace STRICTLY on `train_shared` (900 nodes, ZERO test/val edges!)
     and maps unseen val/test/DM entities purely via closed-form Nyström extension K_{x,tr} U_tr Λ_tr^{-1}.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.linalg import eigh

from build_zero_nn_manifolds import (
    COUNTERFACT_ALL_PROPS,
    build_domain_object_banlist,
    build_tfidf_ppmi_coupling,
    compile_ban_regex,
    normalize_coupling,
    plm_torus_chart,
    row_l2_normalize,
    tokenize_wiki_features,
)


def fast_fenichel_spectral(
    K_tilde: np.ndarray,
    D: int = 256,
    diffusion_t: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact LAPACK symmetric eigensolver for top-D nontrivial slow modes of K_tilde = I - L_K."""
    N = K_tilde.shape[0]
    evals, evecs = eigh(K_tilde, subset_by_index=[N - (D + 2), N - 1])
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    lam = evals[1 : D + 1]
    U = evecs[:, 1 : D + 1]
    w = np.power(np.maximum(lam, 1e-6), diffusion_t)
    Z = row_l2_normalize(U * w[None, :])
    return Z.astype(np.float32), lam.astype(np.float64)


def strict_inductive_nystrom(
    K_raw_wd: np.ndarray,
    K_raw_wiki: np.ndarray,
    train_pos: np.ndarray,
    D: int = 256,
    knn_k: int = 40,
    diffusion_t: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    100% STRICT INDUCTIVE OUT-OF-SAMPLE FENICHEL MANIFOLD:
      - Build normalized coupling graph K_tr ONLY among the 900 train_shared nodes
        (ZERO val/test nodes, ZERO val/test edges anywhere in the basis!).
      - For any unseen node x (val, test, dark memory), compute its raw couplings to train_shared ONLY,
        keep its top-knn_k train neighbors, degree-normalize against train degrees, and apply
        exact closed-form Nyström extension: u(x) = K_tilde_{x, tr} @ U_tr @ diag(1 / lam_tr).
    """
    N = K_raw_wd.shape[0]
    tr = np.asarray(train_pos, dtype=np.int64)
    n_tr = len(tr)

    def _inductive_norm_block(K_full: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        K_tt = K_full[np.ix_(tr, tr)].copy()
        np.fill_diagonal(K_tt, 0.0)
        # Sparsify train-train to symmetric top-k
        k_eff = min(knn_k, n_tr - 2)
        mask = np.zeros_like(K_tt, dtype=bool)
        idx = np.argpartition(-K_tt, kth=k_eff, axis=1)[:, :k_eff]
        mask[np.arange(n_tr)[:, None], idx] = True
        mask = mask | mask.T
        K_tt_s = np.where(mask, K_tt, 0.0)
        deg_tr = K_tt_s.sum(axis=1)
        inv_sq_tr = np.where(deg_tr > 1e-12, 1.0 / np.sqrt(deg_tr), 0.0)
        Kt_tt = (K_tt_s * inv_sq_tr[:, None]) * inv_sq_tr[None, :]
        Kt_tt = 0.5 * (Kt_tt + Kt_tt.T)

        # Out-of-sample rows K_{all, tr}: ZERO edges between non-train nodes!
        K_at = K_full[:, tr].copy()
        # Zero self-edge for train nodes
        for loc_i, glob_i in enumerate(tr):
            K_at[glob_i, loc_i] = 0.0
        # Top-k train neighbors per query node
        mask_a = np.zeros_like(K_at, dtype=bool)
        idx_a = np.argpartition(-K_at, kth=k_eff, axis=1)[:, :k_eff]
        mask_a[np.arange(N)[:, None], idx_a] = True
        K_at_s = np.where(mask_a, K_at, 0.0)
        deg_a = K_at_s.sum(axis=1)
        inv_sq_a = np.where(deg_a > 1e-12, 1.0 / np.sqrt(deg_a), 0.0)
        Kt_at = (K_at_s * inv_sq_a[:, None]) * inv_sq_tr[None, :]
        return Kt_tt, Kt_at

    Kt_wd_tt, Kt_wd_at = _inductive_norm_block(K_raw_wd)
    Kt_wk_tt, Kt_wk_at = _inductive_norm_block(K_raw_wiki)

    Kt_tt = 0.5 * (Kt_wd_tt + Kt_wk_tt)
    # Re-normalize train-train cleanly
    d_tt = Kt_tt.sum(axis=1)
    isq_tt = np.where(d_tt > 1e-12, 1.0 / np.sqrt(d_tt), 0.0)
    Kt_tt = (Kt_tt * isq_tt[:, None]) * isq_tt[None, :]
    Kt_tt = 0.5 * (Kt_tt + Kt_tt.T)

    Kt_at = 0.5 * (Kt_wd_at + Kt_wk_at)
    d_at = Kt_at.sum(axis=1)
    isq_at = np.where(d_at > 1e-12, 1.0 / np.sqrt(d_at), 0.0)
    Kt_at = (Kt_at * isq_at[:, None]) * isq_tt[None, :]

    d_eff = min(D, n_tr - 3)
    evals, evecs = eigh(Kt_tt, subset_by_index=[n_tr - (d_eff + 2), n_tr - 1])
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    lam = evals[1 : d_eff + 1]
    U_tr = evecs[:, 1 : d_eff + 1]

    # Exact closed-form Nyström extension for EVERY node (using train couplings only!)
    # Guard tiny eigenvalues from dividing by near-zero
    safe_lam = np.where(lam > 0.05, lam, 0.05)
    U_all = (Kt_at @ U_tr) / safe_lam[None, :]
    # Restore exact train coordinates on train_pos
    U_all[tr] = U_tr

    w = np.power(np.maximum(lam, 1e-6), diffusion_t)
    Z = row_l2_normalize(U_all * w[None, :])
    return Z.astype(np.float32), {
        "n_train_basis": n_tr,
        "D": d_eff,
        "top_train_evals": [round(float(x), 4) for x in lam[:8]],
        "min_eval_used": round(float(lam[-1]), 4),
    }


def nematic_liquid_crystal_lohe_ode(
    K_tilde: np.ndarray,
    D: int = 256,
    gamma_nem: float = 2.0,
    gamma_mean: float = 0.25,
    steps: int = 300,
    dt: float = 0.30,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    PURE COUPLED-OSCILLATOR LIQUID-CRYSTAL PHYSICS (ZERO EIGENSOLVER, ZERO NEURAL NETS!):
    Integrates the Nematic / Quadrupole Repulsive Lohe ODE on (S^(D-1))^N from
    PURE RANDOM HAAR UNIT VECTORS:

        G(Z) = K_tilde @ Z - gamma_nem * (Z @ (Z^T Z / N)) - gamma_mean * mean(Z)
        dZ/dt = G(Z) - <G(Z), Z> Z               (intrinsic tangent Lohe velocity on S^(D-1))
        Z <- normalize(Z + dt * dZ/dt)            (exact sphere retraction = shellProj 1!)

    Physics interpretation:
      - K_tilde @ Z attracts world-coupled entities into Phase-Locked Modes (PLMs).
      - -gamma_nem * Z (Z^T Z / N) is the Maier-Saupe nematic repulsion gradient of
        -(gamma_nem / 4N) ||Z^T Z||_F^2: any axis that starts hoarding variance gets
        pushed back proportionally to its eigenvalue, preventing frozen-crystal collapse
        (PR -> 2) and locking the oscillators cleanly into the multi-PLM liquid-crystal regime!
    """
    N = K_tilde.shape[0]
    rng = np.random.default_rng(seed)
    Z = row_l2_normalize(rng.standard_normal((N, D)))
    deg_sum = float(K_tilde.sum())
    history: List[Dict[str, float]] = []

    for step in range(steps):
        # Nematic order tensor C = (Z^T Z) / N  (D x D)
        C = (Z.T @ Z) / float(N)
        mean_z = Z.mean(axis=0, keepdims=True)
        # Total physical coupling field
        G = (K_tilde @ Z) - gamma_nem * (Z @ C) - gamma_mean * mean_z
        # Tangential Lohe velocity on S^(D-1)
        proj = np.sum(G * Z, axis=1, keepdims=True)
        V = G - proj * Z
        Z_next = row_l2_normalize(Z + dt * V)
        max_step = float(np.linalg.norm(Z_next - Z, axis=1).max())
        Z = Z_next

        if step in (0, 20, 50, 100, 200, steps - 1):
            KZ = K_tilde @ Z
            H_K = float(np.sum(Z * KZ))
            I_local = H_K / max(deg_sum, 1e-12)
            R_glob = float(np.linalg.norm(Z.mean(axis=0)))
            svals = np.linalg.svd(Z - Z.mean(axis=0, keepdims=True), compute_uv=False)
            p = (svals ** 2) / max(float(np.sum(svals ** 2)), 1e-12)
            pr = float(1.0 / np.sum(p ** 2))
            history.append(
                {
                    "step": step,
                    "I_local": round(I_local, 4),
                    "R_global": round(R_glob, 4),
                    "v3_spread": round(I_local - R_glob ** 2, 4),
                    "PR": round(pr, 2),
                    "max_step": round(max_step, 5),
                }
            )
        if max_step < 1e-4 and step >= 30:
            break

    return Z.astype(np.float32), {
        "steps_run": step + 1,
        "gamma_nem": gamma_nem,
        "gamma_mean": gamma_mean,
        "dt": dt,
        "history": history,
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
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--knn", type=int, default=40)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    ds = json.load(open(args.dataset))
    items = ds["items"]
    id_info = json.load(open(args.entity_ids))
    eval_ids: List[int] = id_info["all_eval_ids"]
    id_to_pos = {eid: p for p, eid in enumerate(eval_ids)}
    tr_pos = np.array([id_to_pos[i] for i in id_info["train_shared"]], dtype=np.int64)
    N = len(eval_ids)

    wiki_raw = json.load(open(cache_dir / "wikipedia_raw.json"))
    wd_raw = json.load(open(cache_dir / "wikidata_raw.json"))
    val_labels = json.load(open(cache_dir / "wikidata_value_labels.json"))
    dom_ban = build_domain_object_banlist(items)
    dom_ban_re = {d: compile_ban_regex(s) for d, s in dom_ban.items()}

    wd_strict_feats: List[List[str]] = []
    wiki_red_feats: List[List[str]] = []
    wd_unred_feats: List[List[str]] = []
    wiki_unred_feats: List[List[str]] = []

    for idx in eval_ids:
        it = items[idx]
        subj = it["subject"]
        dom = it["domain"]
        obj_low = it["object"].strip().lower()
        ban = dom_ban.get(dom, set())
        ban_re = dom_ban_re.get(dom)
        wrec = wiki_raw.get(subj, {})
        qid = wrec.get("qid")
        claims = wd_raw.get(qid, {}).get("claims", {}) if qid else {}

        f_wd_s, f_wd_u = [], []
        for prop, vals in claims.items():
            for v in vals:
                tok = f"WD:{prop}={v}"
                f_wd_u.append(tok)
                if prop in COUNTERFACT_ALL_PROPS:
                    continue
                vl = val_labels.get(v, "").strip().lower()
                if vl and (vl in ban or vl == obj_low):
                    continue
                f_wd_s.append(tok)
                if v != "Q5":
                    f_wd_s.append(f"VAL:{v}")
        wd_strict_feats.append(f_wd_s)
        wd_unred_feats.append(f_wd_u)
        wiki_red_feats.append(
            tokenize_wiki_features(
                wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []),
                subject=subj, ban_phrases=ban, ban_re=ban_re,
            )
        )
        wiki_unred_feats.append(
            tokenize_wiki_features(
                wrec.get("extract", ""), wrec.get("categories", []), wrec.get("links", []),
                subject=subj, ban_phrases=None, ban_re=None,
            )
        )

    K_wd_s, _ = build_tfidf_ppmi_coupling(wd_strict_feats, min_df=2, max_df_frac=0.35)
    K_wiki_r, _ = build_tfidf_ppmi_coupling(wiki_red_feats, min_df=2, max_df_frac=0.35)
    K_wd_u, _ = build_tfidf_ppmi_coupling(wd_unred_feats, min_df=2, max_df_frac=0.45)
    K_wiki_u, _ = build_tfidf_ppmi_coupling(wiki_unred_feats, min_df=2, max_df_frac=0.45)

    Kt_wd_s = normalize_coupling(K_wd_s, knn_k=args.knn)
    Kt_wiki_r = normalize_coupling(K_wiki_r, knn_k=args.knn)
    Kt_fused_s = normalize_coupling(0.5 * (Kt_wd_s + Kt_wiki_r), knn_k=None)
    Kt_fused_u = normalize_coupling(
        0.5 * (normalize_coupling(K_wd_u, knn_k=args.knn) + normalize_coupling(K_wiki_u, knn_k=args.knn)),
        knn_k=None,
    )

    D = args.dim
    print("Computing exact LAPACK Fenichel slow manifolds + Strict Inductive Nyström...", flush=True)
    Z_wd_strict_spec, _ = fast_fenichel_spectral(Kt_wd_s, D=D, diffusion_t=0.0)
    Z_wiki_red_spec, _ = fast_fenichel_spectral(Kt_wiki_r, D=D, diffusion_t=0.0)
    Z_fused_strict_spec_t0, _ = fast_fenichel_spectral(Kt_fused_s, D=D, diffusion_t=0.0)
    Z_fused_strict_spec_t025, _ = fast_fenichel_spectral(Kt_fused_s, D=D, diffusion_t=0.25)
    Z_fused_strict_spec_t05, _ = fast_fenichel_spectral(Kt_fused_s, D=D, diffusion_t=0.5)
    Z_fused_strict_spec_t1, _ = fast_fenichel_spectral(Kt_fused_s, D=D, diffusion_t=1.0)
    Z_fused_unred_spec_t0, _ = fast_fenichel_spectral(Kt_fused_u, D=D, diffusion_t=0.0)
    Z_plm_torus = plm_torus_chart(Z_fused_strict_spec_t0)

    # Strict Inductive Nyström (ZERO val/test edges in eigenspace!)
    Z_ind_nystrom_t0, ind_meta = strict_inductive_nystrom(K_wd_s, K_wiki_r, tr_pos, D=D, knn_k=args.knn, diffusion_t=0.0)
    Z_ind_nystrom_t05, _ = strict_inductive_nystrom(K_wd_s, K_wiki_r, tr_pos, D=D, knn_k=args.knn, diffusion_t=0.5)
    print("  Strict Inductive Nyström meta:", ind_meta, flush=True)

    # Pure-physics Nematic Liquid-Crystal Lohe ODE from RANDOM Haar phases (ZERO eigensolver!)
    lohe_metas: Dict[str, Any] = {}
    lohe_arrays: Dict[str, np.ndarray] = {}
    for g_nem in (1.5, 4.0, 10.0):
        tag = f"Z_lohe_nematic_g{str(g_nem).replace('.', 'p')}_randinit"
        print(f"Integrating Nematic Liquid-Crystal Lohe ODE ({tag}, D={D}) from RANDOM phases...", flush=True)
        Zl, lm = nematic_liquid_crystal_lohe_ode(Kt_fused_s, D=D, gamma_nem=g_nem, gamma_mean=0.5, steps=300, dt=0.25, seed=42)
        lohe_arrays[tag] = Zl
        lohe_metas[tag] = lm
        print(f"  {tag} final:", lm["history"][-1], flush=True)

    rng = np.random.default_rng(12345)
    Z_random_null = row_l2_normalize(rng.standard_normal((N, D))).astype(np.float32)

    out_npz = cache_dir / "zero_nn_manifolds_v2.npz"
    np.savez_compressed(
        out_npz,
        eval_ids=np.array(eval_ids, dtype=np.int32),
        Z_wd_strict_spec=Z_wd_strict_spec,
        Z_wiki_red_spec=Z_wiki_red_spec,
        Z_fused_strict_spec_t0=Z_fused_strict_spec_t0,
        Z_fused_strict_spec_t025=Z_fused_strict_spec_t025,
        Z_fused_strict_spec_t05=Z_fused_strict_spec_t05,
        Z_fused_strict_spec_t1=Z_fused_strict_spec_t1,
        Z_fused_plm_torus=Z_plm_torus,
        Z_inductive_nystrom_t0=Z_ind_nystrom_t0,
        Z_inductive_nystrom_t05=Z_ind_nystrom_t05,
        Z_fused_unredacted_spec_t0=Z_fused_unred_spec_t0,
        Z_random_null=Z_random_null,
        **lohe_arrays,
    )
    with open(cache_dir / "zero_nn_manifolds_v2_meta.json", "w") as f:
        json.dump({"inductive_nystrom": ind_meta, "nematic_lohe": lohe_metas}, f, indent=2)
    print(f"Saved v2 zero-NN manifolds -> {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()

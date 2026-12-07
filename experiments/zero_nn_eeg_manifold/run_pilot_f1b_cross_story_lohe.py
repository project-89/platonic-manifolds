"""
Pilot F1b — Pure-Physics Ablation on Tang et al. (ds003020, UTS01):
Tests the exact physics diagnosis from Pilot F1:
  - Why did standard RBF-kNN `ZeroNN-CC Lohe` drop (`z = +0.42`) on continuous fMRI while rigid
    `SVD + Procrustes R in O(32)` hit `z = +5.71, p = 0.0018, 2-way = 65.6%, 4-way = 43.9%`?
  - Hypothesis: In continuous fMRI (`TR = 2s`), hemodynamic autocorrelation makes every TR's
    nearest RBF neighbors its own immediate time neighbors (`t +/- 1..5`), so an unconstrained
    kNN Lohe graph relaxes into a 1D story timeline instead of semantic cortex geometry!
  - Physics Fix (`Cross-Story / Time-Excluded Lohe Coupling`):
    Mask `K_{ij} = 0` for all pairs `(i, j)` from the same story within `|t_i - t_j| < 15` TRs
    (30 seconds), forcing coupled oscillators in `solve_coherence_capital_lohe` to synchronize
    STRICTLY across distant semantic echoes & different stories!
  - Also tests scaling from 4 stories (`~22 min`) to 8 UTS01 stories (`~45 min`) if cached!
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    GoldilocksWhitener,
    PurePhysics50KAtlas,
)
from run_pilot_f1_tang_fmri_zero_nn import (  # noqa: E402
    TANG_DIR,
    TR_SEC,
    build_tr_semantic_series,
    circular_shift_p,
    make_hrf_lagged_features,
    parse_textgrid_words,
    segment_identification_metrics,
)
from zero_nn.coherence_capital import (  # noqa: E402
    insert_online_coherence_capital,
    solve_coherence_capital_lohe,
)
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

STORIES_8 = [
    "sweetaspie",
    "againstthewind",
    "myfathershands",
    "thetiniestbouquet",
    "wildwomenanddancingqueens",
    "jugglingandjesus",
    "golfclubbing",
    "thetriangleshirtwaistconnection",
]
OUT_JSON = _THIS_DIR / "results_pilot_f1b_tang_fmri_8story_cross_story_lohe.json"
OUT_OOF_NPZ = TANG_DIR / "oof_tang_8story_cc50k.npz"


def ensure_stories(stories: List[str]) -> None:
    s3_base = "https://s3.amazonaws.com/openneuro.org/ds003020/derivatives"
    for s in stories:
        for rel, dst in [
            (f"TextGrids/{s}.TextGrid", TANG_DIR / f"{s}.TextGrid"),
            (f"preprocessed_data/UTS01/{s}.hf5", TANG_DIR / f"{s}.hf5"),
        ]:
            if dst.exists() and dst.stat().st_size > 10_000:
                continue
            tmp = dst.with_suffix(dst.suffix + ".part")
            req = urllib.request.Request(f"{s3_base}/{rel}", headers={"User-Agent": "zero-nn-research/1.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1024 * 1024)
            os.replace(tmp, dst)
            print(f"  [DOWNLOADED] {dst.name} ({dst.stat().st_size/(1024*1024):.1f} MB)")


def fit_time_excluded_lohe_manifold(
    X_tr: np.ndarray,
    story_ids_tr: np.ndarray,
    tr_pos_tr: np.ndarray,
    X_te: np.ndarray,
    dim: int = 48,
    min_tr_gap: int = 15,
    k_nn: int = 20,
    n_steps: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pure-physics Coherence Capital Lohe Manifold where same-story temporal neighbors
    (`story_i == story_j` and `|t_i - t_j| < min_tr_gap`) are EXPLICITLY MASKED OUT (`K_ij = 0`)
    so oscillators cannot lock onto hemodynamic autocorrelation and must couple via genuine
    non-local semantic cortical similarity!
    """
    wh = GoldilocksWhitener(max_kappa=6.0).fit(X_tr)
    U_tr = wh.transform(X_tr)
    U_te = wh.transform(X_te)
    # Unit-normalize whitened cortical states for cosine/RBF geometry
    U_tr_n = U_tr / (np.linalg.norm(U_tr, axis=1, keepdims=True) + EPS)
    U_te_n = U_te / (np.linalg.norm(U_te, axis=1, keepdims=True) + EPS)

    # Pairwise squared Euclidean distance on unit sphere (= 2 - 2 cos)
    S_cos = np.clip(U_tr_n @ U_tr_n.T, -1.0, 1.0)
    D2 = np.maximum(0.0, 2.0 - 2.0 * S_cos)
    # Mask out same-story temporal neighbors within `min_tr_gap` TRs!
    same_story = story_ids_tr[:, None] == story_ids_tr[None, :]
    close_time = np.abs(tr_pos_tr[:, None] - tr_pos_tr[None, :]) < min_tr_gap
    forbidden = same_story & close_time
    D2_masked = D2.copy()
    D2_masked[forbidden] = 1e9

    # Median bandwidth over valid non-local pairs
    valid_vals = D2[~forbidden]
    bw = float(np.median(valid_vals)) + 1e-6
    W = np.exp(-D2_masked / bw)
    W[forbidden] = 0.0
    # Top-k sparsification strictly over non-local semantic neighbors!
    N = len(U_tr)
    K = np.zeros_like(W)
    for i in range(N):
        top = np.argsort(-W[i])[:k_nn]
        K[i, top] = W[i, top]
    K = 0.5 * (K + K.T)
    deg = np.sum(K, axis=1) + EPS
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    K_norm = (K * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    K_norm = 0.5 * (K_norm + K_norm.T) + 0.10 * np.eye(N)

    # Solve Coherence Capital Lohe ODE strictly on non-local coupling graph K!
    Z_tr, bath = solve_coherence_capital_lohe(K_norm, dim=dim, p=0.5, steps=n_steps, seed=seed)

    # Out-of-sample zero-drift insertion of unseen test story TRs via cross-story RBF kernel
    S_te = np.clip(U_te_n @ U_tr_n.T, -1.0, 1.0)
    D2_te = np.maximum(0.0, 2.0 - 2.0 * S_te)
    W_te = np.exp(-D2_te / bw)
    K_te = np.zeros_like(W_te)
    for i in range(len(U_te)):
        top = np.argsort(-W_te[i])[:k_nn]
        K_te[i, top] = W_te[i, top]
    K_te /= (K_te.sum(axis=1, keepdims=True) + EPS)
    Z_te = insert_online_coherence_capital(K_te, bath, query_steps=60)
    return Z_tr, Z_te


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT F1b] Tang ds003020: 8-Story Scaling + Time-Excluded Cross-Story Lohe Manifold ===")
    ensure_stories(STORIES_8)
    atlas = PurePhysics50KAtlas()

    story_fmri: Dict[str, np.ndarray] = {}
    story_S: Dict[str, np.ndarray] = {}
    story_mask: Dict[str, np.ndarray] = {}
    trim_tr = 5  # Verified empirically on train stories in Pilot F1!

    for s in STORIES_8:
        with h5py.File(TANG_DIR / f"{s}.hf5", "r") as f:
            story_fmri[s] = np.asarray(f["data"][:], dtype=np.float64)
        ws = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")
        S, m, _ = build_tr_semantic_series(ws, story_fmri[s].shape[0], atlas, trim_start_tr=trim_tr)
        story_S[s] = S
        story_mask[s] = m
        print(f"  Loaded {s:32s}: TRs={story_fmri[s].shape[0]} ({int(m.sum())} content TRs)")

    # Run 4-story comparison (exact same 4 test stories as Pilot F1!) trained on the OTHER 7 stories!
    test_stories = STORIES_8[:4]
    methods = ("cross_story_lohe_procrustes", "svd_procrustes", "spectral_ridge")
    oof_preds: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in methods}
    fold_results: Dict[str, dict] = {}

    for test_story in test_stories:
        t_f = time.perf_counter()
        train_stories = [s for s in STORIES_8 if s != test_story]
        print(f"\n  --- 7->1 LOSO Fold: Held-Out='{test_story}' (Train={len(train_stories)} stories) ---")

        # Train-only language-cortex voxel selection (top 4,000 coherent voxels, zero test leakage!)
        V_total = story_fmri[test_story].shape[1]
        vox_coh = np.zeros(V_total, dtype=np.float64)
        Y_tr_cat = np.vstack([story_S[s][story_mask[s]] for s in train_stories])
        y_mu0 = Y_tr_cat.mean(axis=0, keepdims=True)
        _, _, Vt_y = np.linalg.svd(Y_tr_cat - y_mu0, full_matrices=False)
        Py32 = Vt_y[:32].T
        for s in train_stories:
            Xs = story_fmri[s]
            m = story_mask[s]
            Ys_p = (story_S[s] - y_mu0) @ Py32
            X_hrf = np.zeros_like(Xs)
            X_hrf[:-3] = 0.5 * (Xs[2:-1] + Xs[3:])
            X_hrf[-3:] = Xs[-1:]
            Xh_m = X_hrf[m] - X_hrf[m].mean(axis=0, keepdims=True)
            Ym = Ys_p[m] / (np.linalg.norm(Ys_p[m], axis=0, keepdims=True) + EPS)
            C_vy = (Xh_m.T @ Ym) / max(1, len(Ym))
            vox_coh += np.sum(C_vy * C_vy, axis=1)
        sel_vox = np.argsort(-vox_coh)[:4000]

        X_tr_raw = np.vstack([story_fmri[s][:, sel_vox] for s in train_stories])
        X_te_raw = story_fmri[test_story][:, sel_vox]
        mu_v = X_tr_raw.mean(axis=0, keepdims=True)
        X_tr_c, X_te_c = X_tr_raw - mu_v, X_te_raw - mu_v

        G_tr = X_tr_c @ X_tr_c.T
        evals, evecs = np.linalg.eigh(G_tr)
        ord_e = np.argsort(evals)[::-1]
        k_svd = 96
        sig = np.sqrt(np.maximum(evals[ord_e[:k_svd]], 1e-8))
        U_tr = evecs[:, ord_e[:k_svd]]
        V_k = (X_tr_c.T @ U_tr) / sig[None, :]
        Z_te_raw = X_te_c @ V_k

        lags = (1, 2, 3, 4)
        F_tr_list, Y_tr_list, sid_list, tpos_list = [], [], [], []
        idx0 = 0
        for si, s in enumerate(train_stories):
            n_s = story_fmri[s].shape[0]
            Zs = U_tr[idx0 : idx0 + n_s] * sig[None, :]
            idx0 += n_s
            Fl = make_hrf_lagged_features(Zs, lags=lags)
            m = story_mask[s]
            F_tr_list.append(Fl[m])
            Y_tr_list.append(story_S[s][m])
            sid_list.append(np.full(int(m.sum()), si, dtype=int))
            tpos_list.append(np.where(m)[0])

        F_tr = np.vstack(F_tr_list)
        Y_tr = np.vstack(Y_tr_list)
        sid_tr = np.concatenate(sid_list)
        tpos_tr = np.concatenate(tpos_list)

        m_te = story_mask[test_story]
        F_te = make_hrf_lagged_features(Z_te_raw, lags=lags)[m_te]
        Y_te = story_S[test_story][m_te]

        f_mu, f_sd = F_tr.mean(axis=0, keepdims=True), F_tr.std(axis=0, keepdims=True) + 1e-6
        F_tr_z, F_te_z = (F_tr - f_mu) / f_sd, (F_te - f_mu) / f_sd
        y_mu = Y_tr.mean(axis=0, keepdims=True)

        # (1) Time-Excluded Cross-Story Coherence Capital Lohe + ONE Procrustes R in O(32)!
        Z_l_tr, Z_l_te = fit_time_excluded_lohe_manifold(
            F_tr_z, sid_tr, tpos_tr, F_te_z, dim=48, min_tr_gap=15, k_nn=20, n_steps=100, seed=42
        )
        c_lohe = fit_rigid_procrustes(Z_l_tr, Y_tr, d_proj=32)
        Yh_lohe = np.ravel(c_lohe.h_mu)[None, :] + c_lohe.transform_source(Z_l_te) @ c_lohe.Ph.T
        Yh_lohe /= np.linalg.norm(Yh_lohe, axis=1, keepdims=True) + EPS

        # (2) Spectral-SVD + ONE Procrustes R in O(32)!
        c_svd = fit_rigid_procrustes(F_tr_z, Y_tr, d_proj=32)
        Yh_svd = np.ravel(c_svd.h_mu)[None, :] + c_svd.transform_source(F_te_z) @ c_svd.Ph.T
        Yh_svd /= np.linalg.norm(Yh_svd, axis=1, keepdims=True) + EPS

        # (3) Closed-Form Spectral Ridge reference
        A = F_tr_z.T @ F_tr_z + 250.0 * np.eye(F_tr_z.shape[1])
        W_r = np.linalg.solve(A, F_tr_z.T @ (Y_tr - y_mu))
        Yh_ridge = F_te_z @ W_r + y_mu
        Yh_ridge /= np.linalg.norm(Yh_ridge, axis=1, keepdims=True) + EPS

        preds = {
            "cross_story_lohe_procrustes": Yh_lohe,
            "svd_procrustes": Yh_svd,
            "spectral_ridge": Yh_ridge,
        }
        fold_out = {"n_train_trs": int(len(F_tr)), "n_eval_trs": int(len(Y_te)), "methods": {}}
        for mname, Yh in preds.items():
            oof_preds[mname][test_story] = Yh
            obs_r, z_sh, p_sh = circular_shift_p(Yh, Y_te, y_mu_train=y_mu, n_shifts=1000, min_shift=10)
            seg_m = segment_identification_metrics(Yh, Y_te, seg_len=10)
            fold_out["methods"][mname] = {
                "tr_centered_cos": obs_r,
                "circ_shift_z": z_sh,
                "circ_shift_p": p_sh,
                "segments_20s": seg_m,
            }
            print(
                f"    [{mname:27s}] TR_ccos={obs_r:+.4f} (z={z_sh:+.2f}, p={p_sh:.4g}) | "
                f"20s-Seg: 2w={seg_m.get('acc_2way',0):.1%}, 4w={seg_m.get('acc_4way',0):.1%}, "
                f"10w={seg_m.get('acc_10way',0):.1%}, full={seg_m.get('acc_full_nway',0):.1%}"
            )
        fold_out["elapsed_s"] = round(time.perf_counter() - t_f, 1)
        fold_results[test_story] = fold_out

    pooled = {}
    for mname in methods:
        Yh_all = np.vstack([oof_preds[mname][s] for s in test_stories])
        Yt_all = np.vstack([story_S[s][story_mask[s]] for s in test_stories])
        obs_r, z_sh, p_sh = circular_shift_p(Yh_all, Yt_all, n_shifts=1000, min_shift=15)
        seg_all = segment_identification_metrics(Yh_all, Yt_all, seg_len=10)
        pooled[mname] = {
            "pooled_tr_ccos": obs_r,
            "pooled_circ_z": z_sh,
            "pooled_circ_p": p_sh,
            "mean_story_2way": float(np.mean([fold_results[s]["methods"][mname]["segments_20s"]["acc_2way"] for s in test_stories])),
            "mean_story_4way": float(np.mean([fold_results[s]["methods"][mname]["segments_20s"]["acc_4way"] for s in test_stories])),
            "mean_story_10way": float(np.mean([fold_results[s]["methods"][mname]["segments_20s"]["acc_10way"] for s in test_stories])),
            "pooled_58seg": seg_all,
        }
        print(
            f"\n  [POOLED 7->1 LOSO · {mname:27s}] TR_ccos={obs_r:+.4f} (z={z_sh:+.2f}, p={p_sh:.4g}) | "
            f"Mean Story: 2w={pooled[mname]['mean_story_2way']:.1%}, 4w={pooled[mname]['mean_story_4way']:.1%}, "
            f"10w={pooled[mname]['mean_story_10way']:.1%} | Pooled 58-seg: 2w={seg_all['acc_2way']:.1%}, "
            f"4w={seg_all['acc_4way']:.1%}, 10w={seg_all['acc_10way']:.1%}"
        )

    # Save upgraded 8-story OOF predictions (compatible with Pilot D3B!)
    npz_payload = {}
    for s in test_stories:
        npz_payload[f"{s}__Y_true"] = story_S[s][story_mask[s]]
        npz_payload[f"{s}__mask"] = story_mask[s]
        for mname in methods:
            npz_payload[f"{s}__{mname}"] = oof_preds[mname][s]
    np.savez_compressed(OUT_OOF_NPZ, **npz_payload)

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_stories_total": len(STORIES_8),
        "test_stories": test_stories,
        "pooled_loso": pooled,
        "per_story": fold_results,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot F1b completed in {out['elapsed_s']}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()

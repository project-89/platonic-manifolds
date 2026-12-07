"""
Pilot F4 — Pure-Physics Zero-NN Scaling Law on Tang / LeBel / Huth
(`Nature Neuroscience 2023`, `OpenNeuro ds003020`, `UTS01`, ALL 28 Stories ≈ 2.5 Hours fMRI!).

Measures the exact 4-point pure-physics data scaling curve on the EXACT SAME 4 held-out unseen
Moth Radio Hour test stories (`sweetaspie`, `againstthewind`, `myfathershands`, `thetiniestbouquet`)
as training data grows `3 -> 7 -> 15 -> 24` stories (~15 min -> ~38 min -> ~82 min -> ~135 min):
  - ZERO neural networks, ZERO backpropagation, ZERO neural language models!
  - Target manifold: frozen pure-physics 50,257-word oscillator atlas `CC_dirJW_50K`.
  - At EVERY scale point (`N_train in {3, 7, 15, 24}`), strictly on training stories only:
      1. Train-only semantic-coherent language-cortex voxel selection (`top 6,000` of `81,126` voxels)
      2. Exact dual-Gram / incremental SVD spatial cortical eigenmodes (`k_svd`) + causal FIR
         hemodynamic lags `(1, 2, 3, 4)` TRs (`+2s..+8s`)
      3. Evaluates TWO pure-physics closed-form bridges into `CC_dirJW_50K`:
           - **`svd_procrustes`**: ONE single rigid orthogonal rotation `R in O(d)` (pure isometric geometry!)
           - **`spectral_ridge`**: Closed-form GCV-tuned ridge regression in cortical eigenmode space
      4. Autocorrelation-preserving circular time-shift permutation test (`1,000` shifts) +
         Tang et al. 20-second segment `2-way`, `4-way`, `10-way`, and `20-way` identification
         (both within-story AND pooled across all 58 segments of the 4 unseen stories!).
  - Saves `cache/tang_ds003020/oof_tang_28story_cc50k.npz` and qualitative pure-physics
    `CC_dirJW_50K` semantic word readouts for the 24-story model!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import EPS, PurePhysics50KAtlas  # noqa: E402
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS  # noqa: E402
from run_pilot_f1_tang_fmri_zero_nn import (  # noqa: E402
    TANG_DIR,
    TR_SEC,
    build_tr_semantic_series,
    circular_shift_p,
    make_hrf_lagged_features,
    parse_textgrid_words,
    segment_identification_metrics,
)
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

MANIFEST_PATH = TANG_DIR / "stories_28_manifest.json"
OUT_JSON = _THIS_DIR / "results_pilot_f4_tang_28story_scaling_law.json"
OUT_OOF_NPZ = TANG_DIR / "oof_tang_28story_cc50k.npz"
TEST_STORIES = ["sweetaspie", "againstthewind", "myfathershands", "thetiniestbouquet"]


def segment_ident_extended(Y_hat: np.ndarray, Y_true: np.ndarray, seg_len: int = 10) -> dict:
    res = segment_identification_metrics(Y_hat, Y_true, seg_len=seg_len)
    # Also compute exact 20-way when n_seg >= 20 (for pooled 58-segment evaluation!)
    T = len(Y_true)
    n_seg = T // seg_len
    if n_seg >= 20:
        P = np.zeros((n_seg, Y_hat.shape[1]), dtype=np.float64)
        G = np.zeros((n_seg, Y_true.shape[1]), dtype=np.float64)
        for k in range(n_seg):
            p = Y_hat[k * seg_len : (k + 1) * seg_len].mean(axis=0)
            g = Y_true[k * seg_len : (k + 1) * seg_len].mean(axis=0)
            P[k] = p / (np.linalg.norm(p) + EPS)
            G[k] = g / (np.linalg.norm(g) + EPS)
        P_c = P - P.mean(axis=0, keepdims=True)
        G_c = G - G.mean(axis=0, keepdims=True)
        P_c /= np.linalg.norm(P_c, axis=1, keepdims=True) + EPS
        G_c /= np.linalg.norm(G_c, axis=1, keepdims=True) + EPS
        S = P_c @ G_c.T
        rng = np.random.default_rng(123)
        hits20 = []
        for i in range(n_seg):
            others = [j for j in range(n_seg) if j != i]
            for _ in range(50):
                foils = rng.choice(others, size=19, replace=False)
                cands = [i] + list(foils)
                hits20.append(1.0 if cands[int(np.argmax([S[i, c] for c in cands]))] == i else 0.0)
        res["acc_20way"] = float(np.mean(hits20))
    return res


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT F4] Pure-Physics Zero-NN 28-Story Scaling Law on Tang et al. (`ds003020`, UTS01) ===")
    manifest = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))
    all_stories: List[str] = manifest["stories"]
    # Keep exact 4 test stories fixed, and order remaining 24 stories cleanly as the scaling pool!
    train_pool = [s for s in all_stories if s not in TEST_STORIES]
    print(f"  Total stories: {len(all_stories)} | Fixed test stories (4): {TEST_STORIES} | Scaling train pool: {len(train_pool)}")

    atlas = PurePhysics50KAtlas()
    trim_tr = 5  # Verified empirically on train stories in Pilot F1

    # Build clean CC50K lexicon for qualitative semantic readouts
    g_mark = "\u0120"
    clean_ids, clean_words = [], []
    seen = set()
    for tid in sorted(atlas.id2tok.keys()):
        ts = atlas.id2tok[tid]
        if ts.startswith(g_mark):
            w = ts[1:].lower()
            if w.isalpha() and len(w) >= 4 and w not in CLOSED_CLASS_STOPWORDS and w not in seen:
                if float(np.linalg.norm(atlas.Z_concat[tid])) > EPS:
                    seen.add(w)
                    clean_ids.append(tid)
                    clean_words.append(w)
    Z_lex = atlas.Z_concat[clean_ids]
    Z_lex /= np.linalg.norm(Z_lex, axis=1, keepdims=True) + EPS
    lex_mu = Z_lex.mean(axis=0, keepdims=True)
    Z_lex_c = Z_lex - lex_mu
    Z_lex_c /= np.linalg.norm(Z_lex_c, axis=1, keepdims=True) + EPS

    def nearest_words(vec: np.ndarray, top_k: int = 8) -> List[str]:
        vc = np.ravel(vec) - np.ravel(lex_mu)
        vc /= np.linalg.norm(vc) + EPS
        return [clean_words[int(i)] for i in np.argsort(-(Z_lex_c @ vc))[:top_k]]

    # Pre-load TextGrid semantic targets (tiny RAM!) and keep fMRI memory light (float32!)
    story_fmri: Dict[str, np.ndarray] = {}
    story_S: Dict[str, np.ndarray] = {}
    story_mask: Dict[str, np.ndarray] = {}
    story_words: Dict[str, List[List[str]]] = {}
    total_trs = 0
    for s in TEST_STORIES + train_pool:
        with h5py.File(TANG_DIR / f"{s}.hf5", "r") as f:
            arr = np.asarray(f["data"][:], dtype=np.float32)  # float32 keeps 28 stories under ~1.7 GB RAM!
        story_fmri[s] = arr
        ws = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")
        S, m, tw = build_tr_semantic_series(ws, arr.shape[0], atlas, trim_start_tr=trim_tr)
        story_S[s] = S
        story_mask[s] = m
        story_words[s] = tw
        total_trs += arr.shape[0]
    print(f"  Loaded all {len(story_fmri)} stories ({total_trs} TRs = {total_trs*TR_SEC/60:.1f} min continuous natural speech) in {time.perf_counter()-t0:.1f}s")

    # Precompute voxelwise HRF-aligned cross-covariance per story ONCE so scaling across 3/7/15/24 is blazingly fast!
    # Wait: Py32 must be computed STRICTLY on each scale's training stories (zero test leakage!),
    # so we compute voxel coherence inside each scale cleanly (takes only ~1.5s per scale!).

    scales = [3, 7, 15, len(train_pool)]
    scaling_curve = {}
    best_24_oof = {}

    for n_tr in scales:
        t_s = time.perf_counter()
        tr_stories = train_pool[:n_tr]
        n_tr_trs = sum(int(story_mask[s].sum()) for s in tr_stories)
        train_min = sum(story_fmri[s].shape[0] for s in tr_stories) * TR_SEC / 60.0
        print(f"\n=== Scale Point: N_train = {n_tr} stories ({n_tr_trs} content TRs, {train_min:.1f} min) -> 4 Unseen Test Stories ===")

        # 1. Train-only language-cortex voxel selection (top 6,000 semantic-coherent voxels, ZERO test leakage!)
        Y_tr_cat = np.vstack([story_S[s][story_mask[s]] for s in tr_stories])
        y_mu0 = Y_tr_cat.mean(axis=0, keepdims=True)
        _, _, Vt_y = np.linalg.svd(Y_tr_cat - y_mu0, full_matrices=False)
        Py32 = Vt_y[:32].T.astype(np.float32)

        V_total = story_fmri[TEST_STORIES[0]].shape[1]
        vox_coh = np.zeros(V_total, dtype=np.float64)
        for s in tr_stories:
            Xs = story_fmri[s]
            m = story_mask[s]
            Ys_p = ((story_S[s] - y_mu0).astype(np.float32)) @ Py32
            X_hrf = np.empty_like(Xs)
            X_hrf[:-3] = 0.5 * (Xs[2:-1] + Xs[3:])
            X_hrf[-3:] = Xs[-1:]
            Xh_m = X_hrf[m]
            Xh_m = Xh_m - Xh_m.mean(axis=0, keepdims=True)
            Ym = Ys_p[m]
            Ym = Ym / (np.linalg.norm(Ym, axis=0, keepdims=True) + np.float32(EPS))
            C_vy = (Xh_m.T @ Ym).astype(np.float64) / max(1, len(Ym))
            vox_coh += np.sum(C_vy * C_vy, axis=1)

        top_v = 6000
        sel_vox = np.argsort(-vox_coh)[:top_v]

        # 2. Exact spatial SVD strictly on the `n_tr` training stories' 6,000 language-cortex voxels!
        X_tr_raw = np.vstack([story_fmri[s][:, sel_vox] for s in tr_stories]).astype(np.float64)
        mu_v = X_tr_raw.mean(axis=0, keepdims=True)
        X_tr_c = X_tr_raw - mu_v

        # When N_tr_total < 6000 (true even at 24 stories: ~4,500 TRs < 6,000 voxels!), dual Gram is exact and fast!
        if X_tr_c.shape[0] <= X_tr_c.shape[1]:
            G_tr = X_tr_c @ X_tr_c.T
            evals, evecs = np.linalg.eigh(G_tr)
            ord_e = np.argsort(evals)[::-1]
            k_svd = min(140, X_tr_c.shape[0] - 2)
            sig = np.sqrt(np.maximum(evals[ord_e[:k_svd]], 1e-8))
            U_tr = evecs[:, ord_e[:k_svd]]
            V_k = (X_tr_c.T @ U_tr) / sig[None, :]
            Z_tr_all = U_tr * sig[None, :]
        else:
            C_vox = X_tr_c.T @ X_tr_c
            evals, evecs = np.linalg.eigh(C_vox)
            ord_e = np.argsort(evals)[::-1]
            k_svd = 140
            V_k = evecs[:, ord_e[:k_svd]]
            Z_tr_all = X_tr_c @ V_k

        # 3. Causal FIR hemodynamic lags (1, 2, 3, 4 TRs = +2s..+8s) strictly per story!
        lags = (1, 2, 3, 4)
        F_tr_list, Y_tr_list = [], []
        idx0 = 0
        for s in tr_stories:
            n_s = story_fmri[s].shape[0]
            Zs = Z_tr_all[idx0 : idx0 + n_s]
            idx0 += n_s
            Fl = make_hrf_lagged_features(Zs, lags=lags)
            m = story_mask[s]
            F_tr_list.append(Fl[m])
            Y_tr_list.append(story_S[s][m])
        F_tr = np.vstack(F_tr_list)
        Y_tr = np.vstack(Y_tr_list)

        f_mu, f_sd = F_tr.mean(axis=0, keepdims=True), F_tr.std(axis=0, keepdims=True) + 1e-6
        F_tr_z = (F_tr - f_mu) / f_sd
        y_mu = Y_tr.mean(axis=0, keepdims=True)
        Y_tr_c = Y_tr - y_mu

        # Fit ONE closed-form Orthogonal Procrustes rotation R in O(d_proc)!
        d_proc = 48 if n_tr >= 15 else 32
        chart_svd = fit_rigid_procrustes(F_tr_z, Y_tr, d_proj=d_proc)

        # Fit Closed-Form Spectral Ridge with analytical GCV alpha selection strictly on train!
        # Since dim D = 140 * 4 = 560 << N_tr (at 15, 24 stories), primal eigendecomposition of F^T F (560x560) is < 0.05s!
        FtF = F_tr_z.T @ F_tr_z
        FtY = F_tr_z.T @ Y_tr_c
        ev_f, U_f = np.linalg.eigh(FtF)
        ev_f = np.maximum(ev_f, 0.0)
        UtFtY = U_f.T @ FtY
        total_y_ss = float(np.sum(Y_tr_c ** 2))
        N_fit = len(F_tr_z)
        best_alpha, best_gcv = 500.0, 1e18
        for alpha in (50.0, 150.0, 400.0, 1000.0, 2500.0, 6000.0, 15000.0):
            # Exact primal GCV without forming N x N matrix!
            # ||Y - F W||^2 = ||Y||^2 - 2 tr(W^T F^T Y) + tr(W^T F^T F W)
            inv_ev = 1.0 / (ev_f + alpha)
            W_u = inv_ev[:, None] * UtFtY
            # rss = total_y_ss - sum((2*ev_f + 2*alpha - ev_f)...) -> exact: sum_i (2*inv_ev - ev_f*inv_ev^2) * ||UtFtY_i||^2
            row_sq = np.sum(UtFtY ** 2, axis=1)
            rss = max(1e-9, total_y_ss - float(np.sum((2.0 * inv_ev - ev_f * (inv_ev ** 2)) * row_sq)))
            df_eff = float(np.sum(ev_f * inv_ev))
            gcv = (rss / N_fit) / max(1e-6, (1.0 - df_eff / N_fit) ** 2)
            if gcv < best_gcv:
                best_gcv = gcv
                best_alpha = alpha
        W_ridge = U_f @ ((1.0 / (ev_f + best_alpha))[:, None] * UtFtY)

        # 4. Evaluate strictly on ALL 4 completely unseen held-out test stories!
        oof_s = {"svd_procrustes": {}, "spectral_ridge": {}}
        per_story_out = {}
        for ts in TEST_STORIES:
            X_te_c = story_fmri[ts][:, sel_vox].astype(np.float64) - mu_v
            Z_te = X_te_c @ V_k
            m_te = story_mask[ts]
            F_te_z = (make_hrf_lagged_features(Z_te, lags=lags)[m_te] - f_mu) / f_sd
            Y_te = story_S[ts][m_te]

            Yh_proc = np.ravel(chart_svd.h_mu)[None, :] + chart_svd.transform_source(F_te_z) @ chart_svd.Ph.T
            Yh_proc /= np.linalg.norm(Yh_proc, axis=1, keepdims=True) + EPS

            Yh_ridge = F_te_z @ W_ridge + y_mu
            Yh_ridge /= np.linalg.norm(Yh_ridge, axis=1, keepdims=True) + EPS

            oof_s["svd_procrustes"][ts] = Yh_proc
            oof_s["spectral_ridge"][ts] = Yh_ridge
            per_story_out[ts] = {}
            for mname, Yh in [("svd_procrustes", Yh_proc), ("spectral_ridge", Yh_ridge)]:
                obs_r, z_sh, p_sh = circular_shift_p(Yh, Y_te, y_mu_train=y_mu, n_shifts=1000, min_shift=10)
                seg_m = segment_ident_extended(Yh, Y_te, seg_len=10)
                per_story_out[ts][mname] = {
                    "tr_ccos": round(obs_r, 4),
                    "circ_z": round(z_sh, 2),
                    "circ_p": round(p_sh, 6),
                    "seg_2w": round(seg_m.get("acc_2way", 0.0), 4),
                    "seg_4w": round(seg_m.get("acc_4way", 0.0), 4),
                    "seg_10w": round(seg_m.get("acc_10way", 0.0), 4),
                    "seg_full": round(seg_m.get("acc_full_nway", 0.0), 4),
                }

        pooled = {}
        for mname in ("svd_procrustes", "spectral_ridge"):
            Yh_all = np.vstack([oof_s[mname][ts] for ts in TEST_STORIES])
            Yt_all = np.vstack([story_S[ts][story_mask[ts]] for ts in TEST_STORIES])
            obs_r, z_sh, p_sh = circular_shift_p(Yh_all, Yt_all, y_mu_train=y_mu, n_shifts=1000, min_shift=15)
            seg_all = segment_ident_extended(Yh_all, Yt_all, seg_len=10)
            m2 = float(np.mean([per_story_out[ts][mname]["seg_2w"] for ts in TEST_STORIES]))
            m4 = float(np.mean([per_story_out[ts][mname]["seg_4w"] for ts in TEST_STORIES]))
            m10 = float(np.mean([per_story_out[ts][mname]["seg_10w"] for ts in TEST_STORIES]))
            pooled[mname] = {
                "pooled_tr_ccos": round(obs_r, 4),
                "pooled_circ_z": round(z_sh, 2),
                "pooled_circ_p": round(p_sh, 6),
                "mean_story_2way": round(m2, 4),
                "mean_story_4way": round(m4, 4),
                "mean_story_10way": round(m10, 4),
                "pooled_58seg_2way": round(seg_all.get("acc_2way", 0.0), 4),
                "pooled_58seg_4way": round(seg_all.get("acc_4way", 0.0), 4),
                "pooled_58seg_10way": round(seg_all.get("acc_10way", 0.0), 4),
                "pooled_58seg_20way": round(seg_all.get("acc_20way", 0.0), 4),
                "pooled_58seg_full58": round(seg_all.get("acc_full_nway", 0.0), 4),
            }
            print(
                f"  [N_tr={n_tr:2d} · {mname:14s}] TR_ccos={obs_r:+.4f} (z={z_sh:+.2f}, p={p_sh:.4g}) | "
                f"MeanStory: 2w={m2:.1%}, 4w={m4:.1%}, 10w={m10:.1%} | "
                f"Pooled 58-seg: 2w={seg_all['acc_2way']:.1%}, 4w={seg_all['acc_4way']:.1%}, "
                f"10w={seg_all['acc_10way']:.1%}, 20w={seg_all.get('acc_20way',0):.1%}"
            )

        scaling_curve[f"train_{n_tr}_stories"] = {
            "n_train_stories": n_tr,
            "n_train_content_trs": n_tr_trs,
            "train_minutes": round(train_min, 1),
            "gcv_alpha": best_alpha,
            "d_proc": d_proc,
            "pooled": pooled,
            "per_test_story": per_story_out,
            "elapsed_s": round(time.perf_counter() - t_s, 1),
        }

        if n_tr == scales[-1]:
            best_24_oof = oof_s
            # Qualitative pure-physics CC_dirJW_50K word clouds on top segments of the 4 unseen stories!
            qual = []
            for ts in TEST_STORIES:
                Yh = oof_s["spectral_ridge"][ts]
                Yt = story_S[ts][story_mask[ts]]
                valid_tr = np.where(story_mask[ts])[0]
                best_seg = None
                for k in range(len(Yh) // 10):
                    p = Yh[k * 10 : (k + 1) * 10].mean(axis=0)
                    g = Yt[k * 10 : (k + 1) * 10].mean(axis=0)
                    pc = p - np.ravel(y_mu)
                    gc = g - np.ravel(y_mu)
                    c = float(np.dot(pc / (np.linalg.norm(pc) + EPS), gc / (np.linalg.norm(gc) + EPS)))
                    ws = []
                    for ti in valid_tr[k * 10 : (k + 1) * 10]:
                        ws.extend(story_words[ts][int(ti)])
                    item = {
                        "story": ts,
                        "seg_idx": k,
                        "centered_cos": round(c, 4),
                        "spoken_words": ws[:16],
                        "zero_nn_cc50k_top8": nearest_words(p, top_k=8),
                    }
                    if best_seg is None or c > best_seg["centered_cos"]:
                        best_seg = item
                if best_seg:
                    qual.append(best_seg)
            scaling_curve["top_24story_qualitative_segments"] = qual

    # Save 24-story OOF predictions
    npz_out = {}
    for ts in TEST_STORIES:
        npz_out[f"{ts}__Y_true"] = story_S[ts][story_mask[ts]]
        npz_out[f"{ts}__mask"] = story_mask[ts]
        for mname in ("svd_procrustes", "spectral_ridge"):
            npz_out[f"{ts}__{mname}"] = best_24_oof[mname][ts]
    np.savez_compressed(OUT_OOF_NPZ, **npz_out)

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "OpenNeuro ds003020 (Tang/LeBel/Huth Nature Neuroscience 2023, UTS01, 28 stories)",
        "test_stories": TEST_STORIES,
        "train_pool_24": train_pool,
        "scaling_curve": scaling_curve,
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot F4 saved -> {OUT_JSON.name} ({out['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()

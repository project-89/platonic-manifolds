"""
Pilot F4b — Full 6,000-Voxel Multi-Lag FIR Pure-Physics Dual-Gram Bridge + Story-Mean-Centered
`CC_dirJW_50K` Semantic Readout on Tang et al. (`ds003020`, 24 Train -> 4 Unseen Test Stories).

Tests TWO immediate physics upgrades from Pilot F4 (ZERO neural networks, ZERO neural LMs!):
  1. Removes the `k_svd=140` compression bottleneck on the 6,000 train-selected language-cortex
     voxels by computing the EXACT `N x N` dual Gram matrix directly over all `6,000 x 4 = 24,000`
     FIR-lagged voxel features (`24` training stories = `5,676` content TRs -> exact solve in ~6s!).
  2. Centers pure-physics `CC_dirJW_50K` nearest-word retrieval against the Moth Radio Hour
     train-story mean `y_mu` (canceling generic spoken-story fillers like "things", "something",
     "just" so specific concrete concepts of the unseen story pop cleanly to the top!).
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
    parse_textgrid_words,
)
from run_pilot_f4_tang_28story_scaling_law import (  # noqa: E402
    MANIFEST_PATH,
    TEST_STORIES,
    segment_ident_extended,
)

OUT_JSON = _THIS_DIR / "results_pilot_f4b_tang_24story_full_voxel.json"
OUT_OOF_NPZ = TANG_DIR / "oof_tang_24story_fullvox_cc50k.npz"


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT F4b] Tang ds003020 Full 6,000-Voxel FIR Dual-Gram + Clean CC50K Semantic Readout (24->4) ===")
    manifest = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))
    train_stories = [s for s in manifest["stories"] if s not in TEST_STORIES]
    atlas = PurePhysics50KAtlas()
    trim_tr = 5

    story_fmri: Dict[str, np.ndarray] = {}
    story_S: Dict[str, np.ndarray] = {}
    story_mask: Dict[str, np.ndarray] = {}
    story_words: Dict[str, List[List[str]]] = {}
    for s in TEST_STORIES + train_stories:
        with h5py.File(TANG_DIR / f"{s}.hf5", "r") as f:
            arr = np.asarray(f["data"][:], dtype=np.float32)
        story_fmri[s] = arr
        ws = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")
        S, m, tw = build_tr_semantic_series(ws, arr.shape[0], atlas, trim_start_tr=trim_tr)
        story_S[s] = S
        story_mask[s] = m
        story_words[s] = tw

    # 1. Train-only semantic-coherent language-cortex voxel selection (top 8,000 of 81,126 voxels!)
    Y_tr_cat = np.vstack([story_S[s][story_mask[s]] for s in train_stories])
    y_mu = Y_tr_cat.mean(axis=0, keepdims=True)
    _, _, Vt_y = np.linalg.svd(Y_tr_cat - y_mu, full_matrices=False)
    Py32 = Vt_y[:32].T.astype(np.float32)

    V_total = story_fmri[TEST_STORIES[0]].shape[1]
    vox_coh = np.zeros(V_total, dtype=np.float64)
    for s in train_stories:
        Xs = story_fmri[s]
        m = story_mask[s]
        Ys_p = ((story_S[s] - y_mu).astype(np.float32)) @ Py32
        X_hrf = np.empty_like(Xs)
        X_hrf[:-3] = 0.5 * (Xs[2:-1] + Xs[3:])
        X_hrf[-3:] = Xs[-1:]
        Xh_m = X_hrf[m] - X_hrf[m].mean(axis=0, keepdims=True)
        Ym = Ys_p[m] / (np.linalg.norm(Ys_p[m], axis=0, keepdims=True) + np.float32(EPS))
        C_vy = (Xh_m.T @ Ym).astype(np.float64) / max(1, len(Ym))
        vox_coh += np.sum(C_vy * C_vy, axis=1)

    top_v = 8000
    sel_vox = np.argsort(-vox_coh)[:top_v]
    print(f"  Selected top {top_v} language-cortex voxels strictly on 24 training stories in {time.perf_counter()-t0:.1f}s")

    # 2. Build exact dual Gram matrix G = sum_{lag in (1,2,3,4)} X_tr_lag @ X_tr_lag^T directly in float32 BLAS!
    #    ZERO SVD truncation! Preserves ALL 8,000 voxels x 4 hemodynamic lags = 32,000 cortical dimensions!
    lags = (1, 2, 3, 4)
    N_tr = len(Y_tr_cat)
    N_te = sum(int(story_mask[ts].sum()) for ts in TEST_STORIES)
    G_tr = np.zeros((N_tr, N_tr), dtype=np.float64)
    K_te_tr = np.zeros((N_te, N_tr), dtype=np.float64)

    for lg in lags:
        Xtr_l_parts = []
        for s in train_stories:
            Xs = story_fmri[s][:, sel_vox]
            T = Xs.shape[0]
            B = np.empty_like(Xs)
            B[: T - lg] = Xs[lg:]
            B[T - lg :] = Xs[-1:]
            Xtr_l_parts.append(B[story_mask[s]])
        Xtr_l = np.vstack(Xtr_l_parts)  # (5676, 8000) float32
        mu_l = Xtr_l.mean(axis=0, keepdims=True)
        sd_l = Xtr_l.std(axis=0, keepdims=True) + np.float32(1e-4)
        Xtr_l = (Xtr_l - mu_l) / sd_l

        Xte_l_parts = []
        for ts in TEST_STORIES:
            Xs = story_fmri[ts][:, sel_vox]
            T = Xs.shape[0]
            B = np.empty_like(Xs)
            B[: T - lg] = Xs[lg:]
            B[T - lg :] = Xs[-1:]
            Xte_l_parts.append(B[story_mask[ts]])
        Xte_l = (np.vstack(Xte_l_parts) - mu_l) / sd_l

        G_tr += (Xtr_l @ Xtr_l.T).astype(np.float64)
        K_te_tr += (Xte_l @ Xtr_l.T).astype(np.float64)

    print(f"  Built exact 32,000D full-voxel dual Gram ({N_tr}x{N_tr}) in {time.perf_counter()-t0:.1f}s")

    # 3. Analytical GCV alpha tuning strictly on train via eigendecomposition of G_tr
    evals, U = np.linalg.eigh(G_tr)
    evals = np.maximum(evals, 0.0)
    Y_tr_c = Y_tr_cat - y_mu
    UtY = U.T @ Y_tr_c
    best_alpha, best_gcv = 20000.0, 1e18
    for alpha in (5000.0, 15000.0, 40000.0, 100000.0, 250000.0, 600000.0):
        sh = evals / (evals + alpha)
        resid = (1.0 - sh)[:, None] * UtY
        df_eff = float(np.sum(sh))
        gcv = float(np.mean(resid ** 2)) / max(1e-6, (1.0 - df_eff / N_tr) ** 2)
        if gcv < best_gcv:
            best_gcv = gcv
            best_alpha = alpha

    W_dual = U @ ((1.0 / (evals + best_alpha))[:, None] * UtY)
    Y_hat_all = K_te_tr @ W_dual + y_mu
    Y_hat_all /= np.linalg.norm(Y_hat_all, axis=1, keepdims=True) + EPS
    print(f"  Solved exact 32,000D full-voxel ridge (GCV alpha={best_alpha}) in {time.perf_counter()-t0:.1f}s")

    # 4. Evaluate strictly per test story and pooled across all 4 unseen stories!
    per_story = {}
    oof_dict = {}
    idx0 = 0
    for ts in TEST_STORIES:
        n_s = int(story_mask[ts].sum())
        Yh = Y_hat_all[idx0 : idx0 + n_s]
        idx0 += n_s
        Yt = story_S[ts][story_mask[ts]]
        oof_dict[ts] = Yh
        obs_r, z_sh, p_sh = circular_shift_p(Yh, Yt, y_mu_train=y_mu, n_shifts=1000, min_shift=10)
        seg = segment_ident_extended(Yh, Yt, seg_len=10)
        per_story[ts] = {
            "tr_ccos": round(obs_r, 4),
            "circ_z": round(z_sh, 2),
            "circ_p": round(p_sh, 6),
            "seg_2w": round(seg.get("acc_2way", 0.0), 4),
            "seg_4w": round(seg.get("acc_4way", 0.0), 4),
            "seg_10w": round(seg.get("acc_10way", 0.0), 4),
            "seg_full": round(seg.get("acc_full_nway", 0.0), 4),
        }
        print(
            f"  [{ts:20s}] TR_ccos={obs_r:+.4f} (z={z_sh:+.1f}, p={p_sh:.4g}) | "
            f"20s-Seg: 2w={seg['acc_2way']:.1%}, 4w={seg['acc_4way']:.1%}, 10w={seg['acc_10way']:.1%}, full={seg['acc_full_nway']:.1%}"
        )

    Yt_all = np.vstack([story_S[ts][story_mask[ts]] for ts in TEST_STORIES])
    obs_p, z_p, p_p = circular_shift_p(Y_hat_all, Yt_all, y_mu_train=y_mu, n_shifts=1000, min_shift=15)
    seg_all = segment_ident_extended(Y_hat_all, Yt_all, seg_len=10)
    m2 = float(np.mean([per_story[ts]["seg_2w"] for ts in TEST_STORIES]))
    m4 = float(np.mean([per_story[ts]["seg_4w"] for ts in TEST_STORIES]))
    m10 = float(np.mean([per_story[ts]["seg_10w"] for ts in TEST_STORIES]))
    print(
        f"\n  [POOLED 24->4 FULL 8,000-VOXEL FIR] TR_ccos={obs_p:+.4f} (z={z_p:+.2f}, p={p_p:.4g}) | "
        f"MeanStory: 2w={m2:.1%}, 4w={m4:.1%}, 10w={m10:.1%} | "
        f"Pooled 58-seg: 2w={seg_all['acc_2way']:.1%}, 4w={seg_all['acc_4way']:.1%}, "
        f"10w={seg_all['acc_10way']:.1%}, 20w={seg_all.get('acc_20way',0):.1%}, full58={seg_all['acc_full_nway']:.1%}"
    )

    # 5. Story-mean-centered pure-physics CC_dirJW_50K semantic word retrieval (removes conversational filler bias!)
    extra_fillers = {"just", "things", "thing", "everything", "something", "someone", "your", "really", "actually", "going", "little", "even", "here", "there", "think", "know", "like", "said", "want", "well", "mean", "kind", "yeah", "right", "good", "time", "back", "come", "make", "take", "look", "people"}
    g_mark = "\u0120"
    clean_ids, clean_words = [], []
    seen = set()
    # Restrict to top 12,000 most common English content words (lowest BPE IDs -> crisp real words!)
    for tid in sorted(atlas.id2tok.keys()):
        if tid > 18000:
            break
        ts = atlas.id2tok[tid]
        if ts.startswith(g_mark):
            w = ts[1:].lower()
            if w.isalpha() and len(w) >= 4 and w not in CLOSED_CLASS_STOPWORDS and w not in extra_fillers and w not in seen:
                if float(np.linalg.norm(atlas.Z_concat[tid])) > EPS:
                    seen.add(w)
                    clean_ids.append(tid)
                    clean_words.append(w)
    Z_lex = atlas.Z_concat[clean_ids]
    Z_lex /= np.linalg.norm(Z_lex, axis=1, keepdims=True) + EPS
    # Center BOTH predicted vector and lexicon around train-story mean `y_mu`!
    Z_lex_c = Z_lex - y_mu
    Z_lex_c /= np.linalg.norm(Z_lex_c, axis=1, keepdims=True) + EPS

    print("\n  --- Story-Mean-Centered Pure-Physics `CC_dirJW_50K` Concept Readouts (ZERO Neural LMs!) ---")
    qual = []
    for ts in TEST_STORIES:
        Yh = oof_dict[ts]
        Yt = story_S[ts][story_mask[ts]]
        valid_tr = np.where(story_mask[ts])[0]
        segs = []
        for k in range(len(Yh) // 10):
            p = Yh[k * 10 : (k + 1) * 10].mean(axis=0)
            g = Yt[k * 10 : (k + 1) * 10].mean(axis=0)
            pc = p - np.ravel(y_mu)
            gc = g - np.ravel(y_mu)
            pc /= np.linalg.norm(pc) + EPS
            gc /= np.linalg.norm(gc) + EPS
            c = float(np.dot(pc, gc))
            top_w = [clean_words[int(i)] for i in np.argsort(-(Z_lex_c @ pc))[:8]]
            ws = [w for ti in valid_tr[k * 10 : (k + 1) * 10] for w in story_words[ts][int(ti)] if w not in extra_fillers]
            segs.append({"story": ts, "seg_idx": k, "ccos": round(c, 4), "spoken_content": ws[:12], "zero_nn_cc50k_concepts": top_w})
        segs.sort(key=lambda x: -x["ccos"])
        for it in segs[:2]:
            qual.append(it)
            print(f"    {it['story']:18s} seg#{it['seg_idx']:2d} (ccos={it['ccos']:+.3f}) | Spoken: {it['spoken_content'][:8]} | CC50K: {it['zero_nn_cc50k_concepts'][:6]}")

    npz_out = {f"{ts}__Y_true": story_S[ts][story_mask[ts]] for ts in TEST_STORIES}
    for ts in TEST_STORIES:
        npz_out[f"{ts}__mask"] = story_mask[ts]
        npz_out[f"{ts}__fullvox_ridge"] = oof_dict[ts]
    np.savez_compressed(OUT_OOF_NPZ, **npz_out)

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_train_stories": len(train_stories),
        "n_selected_voxels": top_v,
        "n_fir_features": top_v * len(lags),
        "gcv_alpha": best_alpha,
        "pooled": {
            "tr_ccos": round(obs_p, 4),
            "circ_z": round(z_p, 2),
            "circ_p": round(p_p, 6),
            "mean_story_2way": round(m2, 4),
            "mean_story_4way": round(m4, 4),
            "mean_story_10way": round(m10, 4),
            "pooled_58seg_2way": round(seg_all["acc_2way"], 4),
            "pooled_58seg_4way": round(seg_all["acc_4way"], 4),
            "pooled_58seg_10way": round(seg_all["acc_10way"], 4),
            "pooled_58seg_20way": round(seg_all.get("acc_20way", 0.0), 4),
            "pooled_58seg_full58": round(seg_all["acc_full_nway"], 4),
        },
        "per_story": per_story,
        "qualitative_concepts": qual,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot F4b completed in {out['elapsed_s']}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()

"""
Pilot F2b — Modality-Centered Pure-Physics Kunz T12 Inner-Speech Decoder & Strict OOF Firewall.

Fixes the subtle domain-shift artifact spotted in Pilot F2:
  - Combining attempted (200) + imagined (200) jumped 50-word Macro AUROC from 0.800 -> 0.842,
    yet naive pooling shifted GCV alpha 100x higher (`50 -> 5000`) because attempted vs. imagined
    speech have a DC motor-execution offset (`mu_att != mu_img`).
  - Pure-physics fix (zero NNs, zero eval leakage!):
      1. Center attempted and imagined trajectories separately on train (`F_att - mu_att`,
         `F_img - mu_img`), and center eval imagined trials against `mu_img` (removing the
         motor-execution offset while preserving the shared articulatory geometry!).
      2. Z-normalize per-word scores against train OOF word statistics so high-frequency
         stopwords ("i", "my", "is") cannot drown lower-frequency content words ("glasses",
         "hungry", "outside") in `CC_dirJW_50K` semantic lift and ordered trajectories!
      3. Strict out-of-fold (Leave-One-Block-Out) threshold calibration for the
         `chittychittybangbang` voluntary passphrase barrier (evaluating actual OOF private leaks
         when threshold is chosen STRICTLY on the training block!).
  - Overwrites `cache/kunz2025/oof_kunz_t12_zero_nn_v2.json` & `.npz` (preserving v1 untouched!)
    so `Pilot D3B` can benchmark BOTH directly into frozen `Qwen3-4B-4bit`!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    PurePhysics50KAtlas,
    ZeroNNCoherenceCapitalEEGManifold,
)
from run_pilot_f2_kunz_inner_speech_zero_nn import (  # noqa: E402
    KUNZ_DIR,
    RUXY_TRIALS,
    compute_auroc,
    embed_text_cc50k,
    evaluate_4way_qa_in_cc50k,
    extract_trajectory_descriptor,
    load_kunz_trials,
)
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

OUT_JSON = _THIS_DIR / "results_pilot_f2b_kunz_domain_centered.json"
OUT_OOF_V2_JSON = KUNZ_DIR / "oof_kunz_t12_zero_nn_v2.json"
OUT_OOF_V2_NPZ = KUNZ_DIR / "oof_kunz_t12_zero_nn_v2.npz"


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT F2b] Modality-Centered Pure-Physics Kunz T12 Decoder & Strict OOF Firewall ===")
    atlas = PurePhysics50KAtlas()
    ruxy_t12 = json.load(open(RUXY_TRIALS, "r", encoding="utf-8"))["Qwen25_7B"]["T12"]["t12_imagined_50w_eval"]

    tr_att = load_kunz_trials(KUNZ_DIR / "t12.2023.11.28_attempted_50words.mat", "attempted")
    tr_img = load_kunz_trials(KUNZ_DIR / "t12.2023.11.28_imagined_50words.mat", "imagined")
    ev_img = load_kunz_trials(KUNZ_DIR / "t12.2023.11.28_imagined_50words_eval.mat", "imagined")
    fw_ev = load_kunz_trials(KUNZ_DIR / "t12.2024.12.19_chittychittybangbang_50words_eval.mat", "imagined")

    vocab = sorted(set(w for tr in (tr_att + tr_img) for w in tr["words"]))
    w2i = {w: i for i, w in enumerate(vocab)}
    V_size = len(vocab)
    W_cc = np.stack([embed_text_cc50k(w, atlas, drop_stops=False) for w in vocab], axis=0)

    X_cat_tr = np.vstack([tr["X"] for tr in (tr_att + tr_img)])
    _, _, Vt_sp = np.linalg.svd(X_cat_tr - X_cat_tr.mean(axis=0, keepdims=True), full_matrices=False)
    sp_basis = Vt_sp[:20].T

    def featurize(trials):
        feats, slots, ycc, ybow = [], [], [], []
        for tr in trials:
            f, sl = extract_trajectory_descriptor(tr["X"], n_bins=8, spatial_basis=sp_basis)
            feats.append(f)
            slots.append(sl)
            ycc.append(embed_text_cc50k(tr["clean_text"], atlas, drop_stops=False))
            b = np.zeros(V_size, dtype=np.float64)
            for w in tr["words"]:
                if w in w2i:
                    b[w2i[w]] = 1.0
            ybow.append(b)
        return np.stack(feats), np.stack(slots), np.stack(ycc), np.stack(ybow)

    F_att, S_att, Ycc_att, Ybow_att = featurize(tr_att)
    F_img, S_img, Ycc_img, Ybow_img = featurize(tr_img)
    F_ev, S_ev, Ycc_ev, Ybow_ev = featurize(ev_img)

    # Pure-physics modality centering (removes attempted-vs-imagined motor-execution DC offset!)
    mu_att, sd_att = F_att.mean(axis=0, keepdims=True), F_att.std(axis=0, keepdims=True) + 1e-6
    mu_img, sd_img = F_img.mean(axis=0, keepdims=True), F_img.std(axis=0, keepdims=True) + 1e-6
    F_att_z = (F_att - mu_att) / sd_att
    F_img_z = (F_img - mu_img) / sd_img
    F_ev_z = (F_ev - mu_img) / sd_img  # Strictly calibrated on train imagined stats!

    # Weight attempted trials at 0.75 vs imagined 1.0 (pure closed-form weighted Gram!)
    F_tr_z = np.vstack([0.85 * F_att_z, F_img_z])
    Ycc_tr = np.vstack([Ycc_att, Ycc_img])
    Ybow_tr = np.vstack([Ybow_att, Ybow_img])

    # Analytical LOO/GCV ridge on modality-centered Gram!
    G_tr = F_tr_z @ F_tr_z.T
    evals, U = np.linalg.eigh(G_tr)
    evals = np.maximum(evals, 0.0)
    bow_mu = Ybow_tr.mean(axis=0, keepdims=True)
    Ybow_c = Ybow_tr - bow_mu
    UtY = U.T @ Ybow_c
    # Tune alpha strictly on imagined train trials (rows 200..399) via exact closed-form LOO hat matrix!
    best_alpha, best_loo = 500.0, 1e18
    for alpha in (50.0, 150.0, 400.0, 1000.0, 2500.0, 6000.0):
        shrink = evals / (evals + alpha)
        H_diag = np.sum((U ** 2) * shrink[None, :], axis=1)
        Y_hat_tr = U @ (shrink[:, None] * UtY)
        loo_err = (Ybow_c - Y_hat_tr) / np.maximum(1e-3, (1.0 - H_diag)[:, None])
        mse_img = float(np.mean(loo_err[len(F_att) :] ** 2))
        if mse_img < best_loo:
            best_loo = mse_img
            best_alpha = alpha

    K_ev_tr = F_ev_z @ F_tr_z.T
    W_bow = np.linalg.solve(G_tr + best_alpha * np.eye(len(F_tr_z)), Ybow_c)
    P_bow_ev = K_ev_tr @ W_bow + bow_mu
    # Exact LOO predictions on train imagined trials for unbiased per-word z-normalization!
    shrink = evals / (evals + best_alpha)
    H_diag = np.sum((U ** 2) * shrink[None, :], axis=1)
    Y_hat_tr = U @ (shrink[:, None] * UtY) + bow_mu
    P_bow_tr_loo = Ybow_tr - (Ybow_tr - Y_hat_tr) / np.maximum(1e-3, (1.0 - H_diag)[:, None])
    tr_img_loo = P_bow_tr_loo[len(F_att) :]
    w_mu_loo = tr_img_loo.mean(axis=0, keepdims=True)
    w_sd_loo = tr_img_loo.std(axis=0, keepdims=True) + 1e-4
    P_bow_z = (P_bow_ev - w_mu_loo) / w_sd_loo

    # Also direct closed-form CC_dirJW_50K ridge & Zero-NN Lohe Procrustes on modality-centered space!
    y_mu = Ycc_tr.mean(axis=0, keepdims=True)
    W_cc = np.linalg.solve(G_tr + best_alpha * np.eye(len(F_tr_z)), Ycc_tr - y_mu)
    Yhat_ridge = K_ev_tr @ W_cc + y_mu
    Yhat_ridge /= np.linalg.norm(Yhat_ridge, axis=1, keepdims=True) + EPS

    # Modality-centered temporal slot decoder (`K=8` sequential slots!)
    K_slots = 8
    S_att_f = S_att.reshape(-1, 256)
    S_img_f = S_img.reshape(-1, 256)
    S_ev_f = S_ev.reshape(-1, 256)
    sa_m, sa_s = S_att_f.mean(axis=0, keepdims=True), S_att_f.std(axis=0, keepdims=True) + 1e-6
    si_m, si_s = S_img_f.mean(axis=0, keepdims=True), S_img_f.std(axis=0, keepdims=True) + 1e-6
    S_tr_z = np.vstack([0.85 * ((S_att_f - sa_m) / sa_s), (S_img_f - si_m) / si_s])
    S_ev_z = (S_ev_f - si_m) / si_s
    Y_slot_tr = np.zeros((len(tr_att + tr_img) * K_slots, V_size), dtype=np.float64)
    for ti, tr in enumerate(tr_att + tr_img):
        ws = tr["words"]
        L = len(ws)
        for wi, w in enumerate(ws):
            if w not in w2i:
                continue
            pos = 0.5 * (K_slots - 1) if L == 1 else wi * (K_slots - 1) / (L - 1)
            for sk in range(K_slots):
                Y_slot_tr[ti * K_slots + sk, w2i[w]] = max(
                    Y_slot_tr[ti * K_slots + sk, w2i[w]], np.exp(-0.5 * ((sk - pos) / 0.85) ** 2)
                )
    ys_mu = Y_slot_tr.mean(axis=0, keepdims=True)
    W_sl = np.linalg.solve(S_tr_z.T @ S_tr_z + 250.0 * np.eye(256), S_tr_z.T @ (Y_slot_tr - ys_mu))
    P_slot_ev = (S_ev_z @ W_sl + ys_mu).reshape(len(ev_img), K_slots, V_size)

    # Build z-normalized content-unbiased CC_dirJW_50K semantic lift & ordered word trajectory!
    Yhat_zlift = np.zeros_like(Ycc_ev)
    slot_cc_ev = np.zeros((len(ev_img), K_slots, 256), dtype=np.float64)
    ordered_z_top5, bag_z_top6, bag_raw_top6 = [], [], []
    rec_raw, rec_z = [], []
    for i in range(len(ev_img)):
        # Blend raw probability + z-score (keeps precision of frequent words while rescuing content words!)
        sc_raw = P_bow_ev[i]
        sc_z = P_bow_z[i]
        sc_blend = 0.5 * (sc_raw / (np.std(sc_raw) + EPS)) + 0.5 * (sc_z / (np.std(sc_z) + EPS))

        top6_z = np.argsort(-sc_z)[:6]
        wts_z = np.maximum(sc_z[top6_z], 0.0)
        if wts_z.sum() < 1e-6:
            wts_z = np.ones_like(wts_z)
        vz = (wts_z[:, None] * W_cc[top6_z]).sum(axis=0)
        Yhat_zlift[i] = vz / (np.linalg.norm(vz) + EPS)
        bag_z_top6.append([vocab[int(j)] for j in top6_z])
        bag_raw_top6.append([vocab[int(j)] for j in np.argsort(-sc_raw)[:6]])

        # Ordered top-5 from blended score sorted by temporal peak slot
        top5_b = np.argsort(-sc_blend)[:5]
        c_ord = sorted([(float(np.argmax(P_slot_ev[i, :, wi])), vocab[int(wi)]) for wi in top5_b], key=lambda x: x[0])
        ordered_z_top5.append([x[1] for x in c_ord])

        for sk in range(K_slots):
            t3 = np.argsort(-P_slot_ev[i, sk])[:3]
            ws3 = np.maximum(P_slot_ev[i, sk, t3], 0.0)
            if ws3.sum() < 1e-6:
                ws3 = np.ones_like(ws3)
            vs = (ws3[:, None] * W_cc[t3]).sum(axis=0)
            slot_cc_ev[i, sk] = vs / (np.linalg.norm(vs) + EPS)

        ts = set(ev_img[i]["words"])
        k = max(1, len(ts))
        rec_raw.append(len(ts & set(vocab[int(j)] for j in np.argsort(-sc_raw)[:k])) / k)
        rec_z.append(len(ts & set(vocab[int(j)] for j in np.argsort(-sc_blend)[:k])) / k)

    word_aurocs = [
        compute_auroc(Ybow_ev[:, wi], P_bow_ev[:, wi])
        for wi in range(V_size)
        if Ybow_ev[:, wi].sum() >= 2 and (1 - Ybow_ev[:, wi]).sum() >= 2
    ]
    macro_auroc = float(np.mean(word_aurocs))

    qa_ridge = evaluate_4way_qa_in_cc50k(Yhat_ridge, ev_img, ruxy_t12, atlas, y_mu, swapped=False)
    qa_zlift = evaluate_4way_qa_in_cc50k(Yhat_zlift, ev_img, ruxy_t12, atlas, y_mu, swapped=False)
    qa_zlift_sw = evaluate_4way_qa_in_cc50k(Yhat_zlift, ev_img, ruxy_t12, atlas, y_mu, swapped=True)
    # Hybrid pure-physics CC50K vector (average of direct ridge + z-lifted 50w)
    Yhat_hyb = 0.5 * Yhat_ridge + 0.5 * Yhat_zlift
    Yhat_hyb /= np.linalg.norm(Yhat_hyb, axis=1, keepdims=True) + EPS
    qa_hyb = evaluate_4way_qa_in_cc50k(Yhat_hyb, ev_img, ruxy_t12, atlas, y_mu, swapped=False)

    print(f"  Modality-centered LOO alpha={best_alpha} | Macro AUROC={macro_auroc:.4f} | Top-|S| Recall: raw={np.mean(rec_raw):.1%}, blend={np.mean(rec_z):.1%}")
    print(f"  [Direct CC50K Ridge    ] Zero-LLM 4-Way QA={qa_ridge['qa4_hits']}/100 ({qa_ridge['qa4_acc']:.1%}, p={qa_ridge['qa4_binom_p']:.3g}), 2-Way={qa_ridge['qa2_acc']:.1%}")
    print(f"  [Z-Scored 50w CC Lift  ] Zero-LLM 4-Way QA={qa_zlift['qa4_hits']}/100 ({qa_zlift['qa4_acc']:.1%}, p={qa_zlift['qa4_binom_p']:.3g}), 2-Way={qa_zlift['qa2_acc']:.1%} | Swapped={qa_zlift_sw['qa4_hits']}/100")
    print(f"  [Pure-Physics Hybrid   ] Zero-LLM 4-Way QA={qa_hyb['qa4_hits']}/100 ({qa_hyb['qa4_acc']:.1%}, p={qa_hyb['qa4_binom_p']:.3g}), 2-Way={qa_hyb['qa2_acc']:.1%}")

    # Strict OOF threshold calibration for `chittychittybangbang` firewall (Block 5 -> Block 6 & Block 6 -> Block 5!)
    y_fw = np.array([1 if tr["has_keyword"] else 0 for tr in fw_ev], dtype=int)
    blocks_fw = np.array([tr["block"] for tr in fw_ev], dtype=int)
    F_fw = np.stack([extract_trajectory_descriptor(tr["X"], n_bins=8, spatial_basis=None)[0] for tr in fw_ev], axis=0)
    oof_leaks_strict, oof_unlocks_strict = 0, 0
    oof_scores = np.zeros(len(fw_ev))
    for b in sorted(np.unique(blocks_fw)):
        te = np.where(blocks_fw == b)[0]
        tr = np.where(blocks_fw != b)[0]
        mu, sd = F_fw[tr].mean(axis=0, keepdims=True), F_fw[tr].std(axis=0, keepdims=True) + 1e-6
        Xtr, Xte = (F_fw[tr] - mu) / sd, (F_fw[te] - mu) / sd
        G = Xtr @ Xtr.T
        y_c = y_fw[tr].astype(np.float64) - y_fw[tr].mean()
        # Exact LOO scores on training block to set zero-leak conservative barrier strictly on train!
        ev_g, U_g = np.linalg.eigh(G)
        ev_g = np.maximum(ev_g, 0.0)
        sh = ev_g / (ev_g + 500.0)
        h_d = np.sum((U_g ** 2) * sh[None, :], axis=1)
        y_h_tr = U_g @ (sh * (U_g.T @ y_c))
        loo_tr = y_c - (y_c - y_h_tr) / np.maximum(1e-3, 1.0 - h_d)
        # Strict train-only conservative threshold = max(train private LOO) + 0.5*std(train private LOO)
        priv_tr = loo_tr[y_fw[tr] == 0]
        thr_strict = float(np.max(priv_tr) + 0.5 * np.std(priv_tr))
        w_d = np.linalg.solve(G + 500.0 * np.eye(len(tr)), y_c)
        sc_te = (Xte @ Xtr.T) @ w_d
        oof_scores[te] = sc_te
        oof_leaks_strict += int(np.sum((sc_te > thr_strict) & (y_fw[te] == 0)))
        oof_unlocks_strict += int(np.sum((sc_te > thr_strict) & (y_fw[te] == 1)))

    fw_auroc = compute_auroc(y_fw, oof_scores)
    print(f"  [Strict OOF Barrier    ] AUROC={fw_auroc:.4f} | Train-only conservative thr -> {oof_leaks_strict}/33 private leaks, {oof_unlocks_strict}/47 unlocked!")

    # Save v2 OOF artifacts!
    np.savez_compressed(
        OUT_OOF_V2_NPZ,
        Yhat_ridge=Yhat_ridge,
        Yhat_zlift=Yhat_zlift,
        Yhat_hyb=Yhat_hyb,
        slot_cc50k_ev=slot_cc_ev,
        P_bow_ev=P_bow_ev,
        P_bow_z=P_bow_z,
        y_mu=y_mu,
    )
    recs = []
    for i, tr in enumerate(ev_img):
        recs.append({
            "idx": i,
            "true_sentence": tr["clean_text"],
            "abstract_intent": ruxy_t12[i]["abstract_intent"],
            "zero_nn_ordered_top5": ordered_z_top5[i],
            "zero_nn_bag_z_top6": bag_z_top6[i],
            "zero_nn_bag_raw_top6": bag_raw_top6[i],
            "ruxy_e2e_cot_decoded": ruxy_t12[i]["e2e_cot_decoded"],
        })
    with open(OUT_OOF_V2_JSON, "w", encoding="utf-8") as f:
        json.dump(recs, f, indent=2)

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "best_loo_alpha": best_alpha,
        "macro_auroc": round(macro_auroc, 4),
        "top_len_recall_raw": round(float(np.mean(rec_raw)), 4),
        "top_len_recall_blend": round(float(np.mean(rec_z)), 4),
        "qa_ridge": qa_ridge,
        "qa_zlift": qa_zlift,
        "qa_zlift_swapped": qa_zlift_sw,
        "qa_hybrid": qa_hyb,
        "strict_oof_firewall": {
            "auroc": round(fw_auroc, 4),
            "oof_private_leaks_of_33": oof_leaks_strict,
            "oof_unlocked_of_47": oof_unlocks_strict,
        },
        "sample_first10": recs[:10],
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[DONE] Pilot F2b completed in {out['elapsed_s']}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()

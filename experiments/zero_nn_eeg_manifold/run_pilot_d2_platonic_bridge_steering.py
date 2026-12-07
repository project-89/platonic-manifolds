"""
Pilot D2 — Two-Hop Pure-Physics Platonic Bridge Steering (`Zero-NN EEG -> CC_dirJW_50K -> Qwen3-4B-4bit`).

Tests WHY direct `EEG -> Qwen3-4B` (`Pilot D`) lost strength after lexical residualization
(`RESID cos = -0.0025`), whereas `EEG -> CC_dirJW_50K` (`Pilot B` + `Audit 2`) stayed strongly
significant (`RESID cos = +0.0698, p = 0.0025`):
  - Hypothesis: Direct 20D PCA of `Qwen3-4B` layer-12 activations on 162 words is dominated by
    orthographic/word-form axes invisible to EEG, whereas `CC_dirJW_50K` is a pure-physics
    oscillator semantic manifold stripped of subword orthography!
  - Two-Hop Pure-Physics Bridge (ZERO neural adapters, ZERO gradient descent):
      Hop 1 (train words only): `Z_EEG (32D) --[Procrustes R1]--> Z_CC (CC_dirJW_50K)`
      Hop 2 (train words only): `Z_CC  (256D) --[Procrustes R2]--> H_Qwen3_L12`
      Wait: ALSO test a **richer zero-EEG-noise Hop 2** calibrated on `300` extra high-frequency
      disjoint dictionary words (ZERO overlap with the 203 test words!) so `R2: CC_50K -> Qwen3`
      is an ultra-clean Platonic text-to-LLM chart exactly like Paper 2 / `E7c`!
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import mlx.core as mx
import mlx_lm
import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    PurePhysics50KAtlas,
    ZeroNNCoherenceCapitalEEGManifold,
)
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS, k_means_spherical  # noqa: E402
from run_pilot_d_live_eeg_steering import (  # noqa: E402
    WF_PAIRED,
    extract_mid_layer_hidden,
    generate_steered_completion,
    run_steered_forward,
    shell_project_back,
)
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

OUT_JSON = _THIS_DIR / "results_pilot_d2_platonic_bridge_steering.json"


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT D2] Two-Hop Platonic Bridge: Zero-NN EEG -> CC_dirJW_50K -> Qwen3-4B-4bit ===")
    atlas = PurePhysics50KAtlas()
    d = np.load(WF_PAIRED, allow_pickle=True)
    X_eeg_all = np.asarray(d["X_eeg"], dtype=np.float64)
    texts = [str(t).strip().lower() for t in d["texts"]]

    word_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, w in enumerate(texts):
        word_to_idx[w].append(i)

    # Primary evaluation cohort: exact same 203 high-count content words (>= 15 trials, zero stopwords)
    words: List[str] = []
    X_list, Zcc_list, nuis_list = [], [], []
    # Disjoint anchor vocabulary (5..14 trials, strictly disjoint from the 203 eval words!) for ultra-clean Hop-2 `CC_50K -> Qwen3` chart!
    anchor_words: List[str] = []
    anchor_Zcc_list = []

    for w, idxs in sorted(word_to_idx.items()):
        if w in CLOSED_CLASS_STOPWORDS or len(w) < 3 or not w.isalpha():
            continue
        vc = atlas.embed_word(w)
        if vc is None:
            continue
        if len(idxs) >= 15:
            words.append(w)
            X_list.append(np.mean(X_eeg_all[idxs], axis=0))
            Zcc_list.append(vc)
            nuis_list.append([float(len(w)), float(np.log1p(len(idxs))), float(np.mean(idxs)) / len(texts)])
        elif len(idxs) >= 4:
            anchor_words.append(w)
            anchor_Zcc_list.append(vc)

    N_w = len(words)
    X_w = np.stack(X_list, axis=0)
    Z_cc = np.stack(Zcc_list, axis=0)
    Nuis = np.stack(nuis_list, axis=0)
    Z_cc_anc = np.stack(anchor_Zcc_list, axis=0)
    print(f"  Eval cohort: N={N_w} content words | Disjoint Hop-2 Platonic anchors: {len(anchor_words)} words")

    K_cls = 8
    cls_labels, _ = k_means_spherical(Z_cc, k=K_cls, n_iters=30, seed=42)

    model, tok = mlx_lm.load("mlx-community/Qwen3-4B-4bit")
    layer_idx = 12
    H_llm = np.zeros((N_w, model.args.hidden_size), dtype=np.float64)
    subj_indices, full_ids_list, word_first_tok_id = [], [], []
    for i, w in enumerate(words):
        hv, si, fids = extract_mid_layer_hidden(model, tok, w, layer_idx)
        H_llm[i] = hv
        subj_indices.append(si)
        full_ids_list.append(fids)
        word_first_tok_id.append(int(tok.encode(" " + w, add_special_tokens=False)[0]))

    H_llm_anc = np.zeros((len(anchor_words), model.args.hidden_size), dtype=np.float64)
    for i, w in enumerate(anchor_words):
        hv, _, _ = extract_mid_layer_hidden(model, tok, w, layer_idx)
        H_llm_anc[i] = hv

    # Fit ONE pure-physics Hop-2 chart `CC_dirJW_50K -> Qwen3-4B` strictly on disjoint anchors + fold train words!
    # Check Hop-2 accuracy (Oracle `CC_dirJW_50K -> Qwen3-4B` on unseen eval words) first!
    S_cc = Z_cc @ Z_cc.T
    np.fill_diagonal(S_cc, -1e9)
    cc_top10_neighbors = [np.argsort(-S_cc[i])[:10].tolist() for i in range(N_w)]
    cls_tok_sets = [
        sorted(set(word_first_tok_id[j] for j in range(N_w) if cls_labels[j] == c))
        for c in range(K_cls)
    ]

    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(N_w), 5)

    H_hat_cc_oracle = np.zeros_like(H_llm)
    H_hat_bridge_raw = np.zeros_like(H_llm)
    H_hat_bridge_resid = np.zeros_like(H_llm)
    H_hat_random = np.zeros_like(H_llm)

    hop1_raw_cos, hop1_resid_cos, hop2_cc_llm_cos, full_bridge_raw_cos, full_bridge_resid_cos = [], [], [], [], []

    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])

        # Hop 2: Ultra-clean Platonic `CC_dirJW_50K -> Qwen3-4B` Procrustes chart on `anchors + train` (ZERO test words!)
        Z_cc_hop2_tr = np.vstack([Z_cc_anc, Z_cc[tr]])
        H_llm_hop2_tr = np.vstack([H_llm_anc, H_llm[tr]])
        d_hop2 = 32
        chart2 = fit_rigid_procrustes(Z_cc_hop2_tr, H_llm_hop2_tr, d_proj=d_hop2)
        r_shell = float(np.mean(np.linalg.norm(H_llm_hop2_tr - chart2.h_mu[None, :], axis=1)))

        # Oracle CC_50K -> Qwen3-4B (zero EEG, pure text-oscillator E7c bridge!)
        Zcc_te_p2 = chart2.transform_source(Z_cc[te])
        H_hat_cc_oracle[te] = shell_project_back(Zcc_te_p2, chart2, r_shell)
        Ht_p2 = chart2.project_target(H_llm[te])
        hop2_cc_llm_cos.extend(
            np.sum(
                (Zcc_te_p2 / (np.linalg.norm(Zcc_te_p2, axis=1, keepdims=True) + EPS))
                * (Ht_p2 / (np.linalg.norm(Ht_p2, axis=1, keepdims=True) + EPS)),
                axis=1,
            ).tolist()
        )

        # Random norm-matched control on exact same Hop-2 shell
        H_hat_random[te] = shell_project_back(rng.standard_normal((len(te), d_hop2)), chart2, r_shell)

        # Hop 1A (RAW): Zero-NN EEG -> CC_dirJW_50K -> Qwen3-4B!
        man = ZeroNNCoherenceCapitalEEGManifold(dim=32, p=0.5, max_kappa=6.0, n_steps=120, seed=42 + fi).fit(X_w[tr])
        Z_tr = man.Z_ref_
        Z_te, _ = man.transform(X_w[te], n_steps=80)
        d_hop1 = 20
        chart1 = fit_rigid_procrustes(Z_tr, Z_cc[tr], d_proj=d_hop1)
        Z_hat_cc_p1 = chart1.transform_source(Z_te)
        # Reconstruct predicted unit vector in CC_dirJW_50K (256D)
        Z_hat_cc_256 = chart1.h_mu[None, :] + Z_hat_cc_p1 @ chart1.Ph.T
        Z_hat_cc_256 = Z_hat_cc_256 / (np.linalg.norm(Z_hat_cc_256, axis=1, keepdims=True) + EPS)
        # Measure Hop-1 cosine in CC PCA space
        C_te_p1 = chart1.project_target(Z_cc[te])
        hop1_raw_cos.extend(
            np.sum(
                (Z_hat_cc_p1 / (np.linalg.norm(Z_hat_cc_p1, axis=1, keepdims=True) + EPS))
                * (C_te_p1 / (np.linalg.norm(C_te_p1, axis=1, keepdims=True) + EPS)),
                axis=1,
            ).tolist()
        )
        # Push predicted CC_50K vector through Hop-2 chart into Qwen3-4B!
        Z_bridge_p2 = chart2.transform_source(Z_hat_cc_256)
        H_hat_bridge_raw[te] = shell_project_back(Z_bridge_p2, chart2, r_shell)
        full_bridge_raw_cos.extend(
            np.sum(
                (Z_bridge_p2 / (np.linalg.norm(Z_bridge_p2, axis=1, keepdims=True) + EPS))
                * (Ht_p2 / (np.linalg.norm(Ht_p2, axis=1, keepdims=True) + EPS)),
                axis=1,
            ).tolist()
        )

        # Hop 1B (RESIDUALIZED [word_length, log_freq, stream_pos] strictly on train!):
        n_mu = Nuis[tr].mean(axis=0)
        n_sd = Nuis[tr].std(axis=0) + 1e-8
        N_tr = np.hstack([(Nuis[tr] - n_mu) / n_sd, np.ones((len(tr), 1))])
        N_te = np.hstack([(Nuis[te] - n_mu) / n_sd, np.ones((len(te), 1))])
        Bx, _, _, _ = np.linalg.lstsq(N_tr, X_w[tr], rcond=None)
        Bc, _, _, _ = np.linalg.lstsq(N_tr, Z_cc[tr], rcond=None)
        X_tr_r, X_te_r = X_w[tr] - N_tr @ Bx, X_w[te] - N_te @ Bx
        C_tr_r, C_te_r = Z_cc[tr] - N_tr @ Bc, Z_cc[te] - N_te @ Bc

        man_r = ZeroNNCoherenceCapitalEEGManifold(dim=32, p=0.5, max_kappa=6.0, n_steps=120, seed=142 + fi).fit(X_tr_r)
        Z_tr_r = man_r.Z_ref_
        Z_te_r, _ = man_r.transform(X_te_r, n_steps=80)
        chart1_r = fit_rigid_procrustes(Z_tr_r, C_tr_r, d_proj=d_hop1)
        Z_hat_cc_rp1 = chart1_r.transform_source(Z_te_r)
        C_te_rp1 = chart1_r.project_target(C_te_r)
        hop1_resid_cos.extend(
            np.sum(
                (Z_hat_cc_rp1 / (np.linalg.norm(Z_hat_cc_rp1, axis=1, keepdims=True) + EPS))
                * (C_te_rp1 / (np.linalg.norm(C_te_rp1, axis=1, keepdims=True) + EPS)),
                axis=1,
            ).tolist()
        )
        # Lift residualized semantic vector back to CC_50K around global train mean chart1.h_mu (zero test nuisance info!)
        Z_hat_cc_r256 = chart1.h_mu[None, :] + Z_hat_cc_rp1 @ chart1_r.Ph.T
        Z_hat_cc_r256 = Z_hat_cc_r256 / (np.linalg.norm(Z_hat_cc_r256, axis=1, keepdims=True) + EPS)
        Z_bridge_rp2 = chart2.transform_source(Z_hat_cc_r256)
        H_hat_bridge_resid[te] = shell_project_back(Z_bridge_rp2, chart2, r_shell)
        full_bridge_resid_cos.extend(
            np.sum(
                (Z_bridge_rp2 / (np.linalg.norm(Z_bridge_rp2, axis=1, keepdims=True) + EPS))
                * (Ht_p2 / (np.linalg.norm(Ht_p2, axis=1, keepdims=True) + EPS)),
                axis=1,
            ).tolist()
        )

    print(
        f"  Hop-1 (EEG->CC_50K)   OOF cos: RAW={np.mean(hop1_raw_cos):+.4f} | RESID={np.mean(hop1_resid_cos):+.4f}\n"
        f"  Hop-2 (CC_50K->Qwen3) OOF cos: ORACLE={np.mean(hop2_cc_llm_cos):+.4f}\n"
        f"  2-Hop (EEG->CC->Qwen) OOF cos: RAW={np.mean(full_bridge_raw_cos):+.4f} | RESID={np.mean(full_bridge_resid_cos):+.4f}"
    )

    # Exact same deterministic pairings as Pilot D!
    rng_pair = np.random.default_rng(2026)
    base_idx = np.zeros(N_w, dtype=int)
    shuf_donor_idx = np.zeros(N_w, dtype=int)
    for i in range(N_w):
        diff_cls = np.where(cls_labels != cls_labels[i])[0]
        base_idx[i] = int(rng_pair.choice(diff_cls))
        shuf_donor_idx[i] = int(rng_pair.choice(diff_cls))

    arm_names = [
        "SHAM_ZERO",
        "CC50K_PLATONIC_ORACLE",
        "BRIDGE_EEG_RAW",
        "BRIDGE_EEG_RESID",
        "SHUFFLED_BRIDGE_NULL",
        "NORM_MATCHED_RANDOM",
    ]
    nbr_logp: Dict[str, List[float]] = {a: [] for a in arm_names}
    cls_logodds: Dict[str, List[float]] = {a: [] for a in arm_names}
    cls_correct: Dict[str, List[int]] = {a: [] for a in arm_names}

    t_s = time.perf_counter()
    for i in range(N_w):
        bi = int(base_idx[i])
        si = int(shuf_donor_idx[i])
        fids = full_ids_list[bi]
        s_pos = subj_indices[bi]
        c_donor = int(cls_labels[i])
        nbr_toks = sorted(set(word_first_tok_id[j] for j in cc_top10_neighbors[i] if j != bi))
        patches = {
            "SHAM_ZERO": None,
            "CC50K_PLATONIC_ORACLE": H_hat_cc_oracle[i],
            "BRIDGE_EEG_RAW": H_hat_bridge_raw[i],
            "BRIDGE_EEG_RESID": H_hat_bridge_resid[i],
            "SHUFFLED_BRIDGE_NULL": H_hat_bridge_raw[si],
            "NORM_MATCHED_RANDOM": H_hat_random[i],
        }
        for a in arm_names:
            lp = run_steered_forward(model, fids, s_pos, layer_idx, patches[a])
            nbr_logp[a].append(float(np.mean(lp[nbr_toks])))
            c_scores = np.array([float(np.mean(lp[cls_tok_sets[c]])) for c in range(K_cls)])
            other = float(np.mean([c_scores[c] for c in range(K_cls) if c != c_donor]))
            cls_logodds[a].append(float(c_scores[c_donor] - other))
            cls_correct[a].append(int(int(np.argmax(c_scores)) == c_donor))

    print(f"  Completed {N_w * len(arm_names)} live Qwen3-4B GPU forward passes in {time.perf_counter() - t_s:.1f}s!")
    summary = {}
    for a in arm_names:
        summary[a] = {
            "mean_donor_nbr_logp": float(np.mean(nbr_logp[a])),
            "mean_8cls_logodds": float(np.mean(cls_logodds[a])),
            "acc_8cls": float(np.mean(cls_correct[a])),
        }
        print(
            f"  [{a:22s}] Nbr_logp={summary[a]['mean_donor_nbr_logp']:+.4f} | "
            f"8-Cls_LO={summary[a]['mean_8cls_logodds']:+.4f} | 8-Cls_Acc={summary[a]['acc_8cls']:.1%}"
        )

    contrasts = {}
    for test_arm in ("CC50K_PLATONIC_ORACLE", "BRIDGE_EEG_RAW", "BRIDGE_EEG_RESID"):
        for ctrl_arm in ("SHUFFLED_BRIDGE_NULL", "NORM_MATCHED_RANDOM", "SHAM_ZERO"):
            d_nbr = np.array(nbr_logp[test_arm]) - np.array(nbr_logp[ctrl_arm])
            d_cls = np.array(cls_logodds[test_arm]) - np.array(cls_logodds[ctrl_arm])
            p_nbr = float(stats.wilcoxon(d_nbr, alternative="greater").pvalue)
            p_cls = float(stats.wilcoxon(d_cls, alternative="greater").pvalue)
            key = f"{test_arm}_vs_{ctrl_arm}"
            contrasts[key] = {
                "delta_nbr_logp": float(np.mean(d_nbr)),
                "win_rate_nbr": float(np.mean(d_nbr > 0)),
                "wilcoxon_p_nbr": p_nbr,
                "delta_8cls_logodds": float(np.mean(d_cls)),
                "win_rate_8cls": float(np.mean(d_cls > 0)),
                "wilcoxon_p_8cls": p_cls,
            }
            print(
                f"  CONTRAST {key:44s}: "
                f"Δnbr={np.mean(d_nbr):+.4f} (win={np.mean(d_nbr>0):.1%}, p={p_nbr:.4g}) | "
                f"Δ8cls={np.mean(d_cls):+.4f} (win={np.mean(d_cls>0):.1%}, p={p_cls:.4g})"
            )

    # Top 5 qualitative steered completions for BRIDGE_EEG_RESID vs SHUFFLED_BRIDGE_NULL!
    d_res = np.array(nbr_logp["BRIDGE_EEG_RESID"]) - np.array(nbr_logp["SHUFFLED_BRIDGE_NULL"])
    top_idx = np.argsort(-d_res)[:5].tolist()
    examples = []
    print("\n  --- [Live Qualitative Completions via Two-Hop Platonic Bridge (RESID)] ---")
    for idx in top_idx:
        bi = int(base_idx[idx])
        si = int(shuf_donor_idx[idx])
        fids = full_ids_list[bi]
        s_pos = subj_indices[bi]
        ex = {
            "base_word": words[bi],
            "donor_eeg_word": words[idx],
            "delta_nbr_resid_vs_shuf": float(d_res[idx]),
            "SHAM": generate_steered_completion(model, tok, fids, s_pos, layer_idx, None, 8),
            "CC50K_ORACLE": generate_steered_completion(model, tok, fids, s_pos, layer_idx, H_hat_cc_oracle[idx], 8),
            "BRIDGE_EEG_RAW": generate_steered_completion(model, tok, fids, s_pos, layer_idx, H_hat_bridge_raw[idx], 8),
            "BRIDGE_EEG_RESID": generate_steered_completion(model, tok, fids, s_pos, layer_idx, H_hat_bridge_resid[idx], 8),
            "SHUFFLED_BRIDGE": generate_steered_completion(model, tok, fids, s_pos, layer_idx, H_hat_bridge_raw[si], 8),
        }
        examples.append(ex)
        print(
            f"  Base='{ex['base_word']}' + EEG('{ex['donor_eeg_word']}') [Δ_resid={ex['delta_nbr_resid_vs_shuf']:+.3f}]:\n"
            f"    SHAM            : {ex['SHAM']}\n"
            f"    CC50K_ORACLE    : {ex['CC50K_ORACLE']}\n"
            f"    BRIDGE_EEG_RAW  : {ex['BRIDGE_EEG_RAW']}\n"
            f"    BRIDGE_EEG_RESID: {ex['BRIDGE_EEG_RESID']}\n"
            f"    SHUFFLED_BRIDGE : {ex['SHUFFLED_BRIDGE']}"
        )

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_content_words": N_w,
        "n_disjoint_anchors": len(anchor_words),
        "hop1_raw_cos": float(np.mean(hop1_raw_cos)),
        "hop1_resid_cos": float(np.mean(hop1_resid_cos)),
        "hop2_cc_llm_cos": float(np.mean(hop2_cc_llm_cos)),
        "full_bridge_raw_cos": float(np.mean(full_bridge_raw_cos)),
        "full_bridge_resid_cos": float(np.mean(full_bridge_resid_cos)),
        "summary": summary,
        "contrasts": contrasts,
        "qualitative_examples": examples,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot D2 completed in {out['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()

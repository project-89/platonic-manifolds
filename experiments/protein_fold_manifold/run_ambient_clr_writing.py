#!/usr/bin/env python3
"""PROT-P09 Stage 2: Blind Natural Multi-Sentence Biological Writing from Native Ambient-Space
Living Coherence-Capital Spheres (dK/dt != 0 on S^{212} & S^{618}, ZERO 64D Spectral Bottleneck).

Tests our exact variational ambient-space Living Coherence-Capital Sphere directly on native
S^{212} (pure Surface+Pocket physics, ZERO backbone torsion) and S^{618} (Hybrid) against:
  - Exact matched Settled Fixed-K (du/dt != 0, dK/dt = 0) and Raw Static (du/dt = 0, dK/dt = 0) controls
  - Direct paired comparison against PROT-P08's 64D spectral living sphere (eliminating the bottleneck!)
  - ZERO-WEIGHT direct living-coupling transport (Kreadout = ln I_0(K_qj^*)) AND ZERO-WEIGHT NW15
  - Strictly mean-centered Superfamily-Grouped 5-Fold CAL-Only CV Ridge across all linear arms
  - Matched Backbone, Amino-Acid Sequence (20D), Elemental (5D), Bulk (4D), Swapped, Shuffled & Oracle controls
on the EXACT sealed 100% domain-verified catalytic cohort (448 CAL -> 120 TEST: 33 RemHom + 87 UnseenSF)
using the locked Pure-English Conformal Equalized Writing Basins (b_eq, alpha = 0.70 from PROT-P06).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.protein_fold_manifold.run_equalized_basin_writing import (
    ALPHA_EQ,
    B_EQ_VEC,
    conformal_recenter_s2,
)
from experiments.protein_fold_manifold.run_scaled_writing import (
    BLIND_WRITE_USER,
    FUNC_KEYS,
    V_SIMPLEX,
    build_writing_concept_atlas,
    cluster_paired_test,
    compute_depth_layers,
    det_seed,
    fit_spherical_nw_simplex,
    format_chat_prompt,
    generate_steered_batch,
    grade_text_rubric,
    holm_adjust,
    run_blind_judge,
)

SEED = 20261231
P07_DIR = ROOT / "results" / "protein_catalytic_domain"
OUT_DIR = ROOT / "results" / "protein_ambient_clr"


def build_sf_grouped_folds(sf_ids: list[str], n_folds: int = 5) -> list[np.ndarray]:
    uniq_sf = sorted(set(sf_ids))
    sf_to_idxs: dict[str, list[int]] = {s: [] for s in uniq_sf}
    for i, s in enumerate(sf_ids):
        sf_to_idxs[s].append(i)
    uniq_sf.sort(key=lambda s: (-len(sf_to_idxs[s]), s))
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for s in uniq_sf:
        tgt = int(np.argmin([len(f) for f in folds]))
        folds[tgt].extend(sf_to_idxs[s])
    return [np.array(f, dtype=int) for f in folds]


def kreadout_unit_simplex(nb_q: np.ndarray, W_q: np.ndarray, y_cal: np.ndarray) -> np.ndarray:
    """ZERO-WEIGHT direct physical transport onto S^2 using evolved living couplings w_qj = ln I_0(K_qj^*)."""
    n_q = nb_q.shape[0]
    U = np.zeros((n_q, 3), dtype=np.float64)
    for i in range(n_q):
        w = W_q[i].astype(np.float64)
        vec = w @ V_SIMPLEX[y_cal[nb_q[i]]]
        nrm = float(np.linalg.norm(vec))
        U[i] = vec / max(nrm, 1e-12)
    return U


def fit_centered_ridge_unit_simplex_sf_cv5(
    Zc: np.ndarray,
    yc: np.ndarray,
    Zt: np.ndarray,
    cal_folds: list[np.ndarray],
    lams=(0.3, 1.0, 3.0, 10.0, 30.0),
) -> tuple[np.ndarray, float, float]:
    """Strictly mean-centered Ridge -> S^2 with lambda selected solely by Superfamily-Grouped 5-fold CAL CV."""
    n = len(yc)
    Y_oh = np.eye(4, dtype=np.float64)[yc] * 2.0 - 1.0
    best_lam, best_cv = 3.0, -1.0
    for lam in lams:
        cor = 0
        for va in cal_folds:
            tr = np.setdiff1d(np.arange(n), va)
            mu = Zc[tr].mean(axis=0, keepdims=True)
            Xtr, Xva = Zc[tr] - mu, Zc[va] - mu
            W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Zc.shape[1]), Xtr.T @ Y_oh[tr])
            cor += int(np.sum(np.argmax(Xva @ W, axis=1) == yc[va]))
        acc = float(cor) / float(n)
        if acc > best_cv:
            best_cv, best_lam = acc, float(lam)

    mu = Zc.mean(axis=0, keepdims=True)
    Xtr, Xte = Zc - mu, Zt - mu
    Y_cal = V_SIMPLEX[yc]
    W = np.linalg.solve(Xtr.T @ Xtr + best_lam * np.eye(Zc.shape[1]), Xtr.T @ Y_cal)
    U = Xte @ W
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    return U, float(best_lam), float(best_cv)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        dev_name = f"{torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB)"
        gen_bs = 40 if vram_gb >= 35.0 else 24
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        model_dtype = torch.bfloat16
        dev_name = "Apple Silicon MPS (64 GB unified)"
        gen_bs = 30
    else:
        device = torch.device("cpu")
        model_dtype = torch.float32
        dev_name = "CPU"
        gen_bs = 12

    repo = args.model
    meta = json.loads((P07_DIR / "catalytic_cohort_metadata.json").read_text())
    s1 = json.loads((OUT_DIR / "stage1_ambient_clr_summary.json").read_text())
    cal_recs = meta["cal_records"]
    test_recs = meta["test_records"]
    cal_sfs = [r["superfamily_id"] for r in cal_recs]
    cal_folds = build_sf_grouped_folds(cal_sfs, n_folds=5)

    b = dict(np.load(OUT_DIR / "ambient_clr_bundle.npz"))
    y_cal = b["y_cal"].astype(int)
    y_test = b["y_test"].astype(int)
    reg_test = np.array([r["test_regime"] for r in test_recs])
    m_rem = reg_test == "twilight_remote_homolog"
    m_uns = reg_test == "unseen_superfamily"

    print(
        f"[PROT-P09 Stage 2] Device: {dev_name} | model={repo} | CAL={len(y_cal)} -> "
        f"100% Catalytic TEST={len(y_test)} (RemHom={int(m_rem.sum())}, UnseenSF={int(m_uns.sum())})",
        flush=True,
    )

    cv_log: dict[str, dict] = {}

    def _crd(name: str, Zc: np.ndarray, Zt: np.ndarray) -> np.ndarray:
        u, lam, cv = fit_centered_ridge_unit_simplex_sf_cv5(Zc.astype(np.float64), y_cal, Zt.astype(np.float64), cal_folds)
        cv_log[name] = {"sf_cv5_lam": lam, "sf_cv5_cal_acc": cv}
        return u

    # Native S^212 Ambient Living Lattice (ZERO backbone, ZERO 64D bottleneck, ZERO learned weights!)
    U_amb_live_kr = kreadout_unit_simplex(b["nb_sp_amb_live"], b["W_sp_amb_live"], y_cal)
    U_amb_fixK_kr = kreadout_unit_simplex(b["nb_sp_amb_fix"], b["W_sp_amb_fix"], y_cal)
    U_amb_live_nw = fit_spherical_nw_simplex(b["U_sp_amb_cal_live"].astype(np.float64), y_cal, b["U_sp_amb_test_live"].astype(np.float64), k=15, tau=0.08)
    U_amb_fixK_nw = fit_spherical_nw_simplex(b["U_sp_amb_cal_fix"].astype(np.float64), y_cal, b["U_sp_amb_test_fix"].astype(np.float64), k=15, tau=0.08)
    U_amb_raw_nw = fit_spherical_nw_simplex(b["Xsp_cal"].astype(np.float64), y_cal, b["Xsp_test"].astype(np.float64), k=15, tau=0.08)
    U_64d_live_nw = fit_spherical_nw_simplex(b["Z_sp_64d_cal_live"].astype(np.float64), y_cal, b["Z_sp_64d_test_live"].astype(np.float64), k=15, tau=0.08)

    # Native S^212 3-way centered Ridge causal ladder
    U_amb_live_rd = _crd("amb_live_cridge", b["U_sp_amb_cal_live"], b["U_sp_amb_test_live"])
    U_amb_fixK_rd = _crd("amb_fixK_cridge", b["U_sp_amb_cal_fix"], b["U_sp_amb_test_fix"])
    U_amb_raw_rd = _crd("amb_raw_cridge", b["Xsp_cal"], b["Xsp_test"])

    # Native S^618 Hybrid Ambient Living Lattice (Surf+Pocket+Backbone)
    U_hyb_live_kr = kreadout_unit_simplex(b["nb_hyb_amb_live"], b["W_hyb_amb_live"], y_cal)
    U_hyb_live_rd = _crd("hyb_amb_live_cridge", b["U_hyb_amb_cal_live"], b["U_hyb_amb_test_live"])

    # Matched physical, sequence, shuffle, swap & oracle controls (all strictly centered SF-CV Ridge)
    U_bb_rd = _crd("bb_only_cridge", b["Xbb_cal"], b["Xbb_test"])
    U_aa_rd = _crd("aacomp20d_cridge", b["Xaa_cal"], b["Xaa_test"])
    U_el_rd = _crd("elem5d_cridge", b["Xel_cal"], b["Xel_test"])
    U_bk_rd = _crd("bulk4d_cridge", b["Xbk_cal"], b["Xbk_test"])

    rng = np.random.default_rng(SEED + 77)
    y_shuf = y_cal[rng.permutation(len(y_cal))]
    U_shuf = kreadout_unit_simplex(b["nb_sp_amb_live"], b["W_sp_amb_live"], y_shuf)
    R_cyc = 0.75 * (V_SIMPLEX.T @ V_SIMPLEX[[1, 2, 3, 0]])
    U_swapped = U_amb_live_kr @ R_cyc
    U_oracle = V_SIMPLEX[y_test]

    arm_specs: dict[str, tuple[np.ndarray, bool, float]] = {
        "unpatched": (np.zeros_like(U_oracle), False, 0.0),
        "eq_amb_live_Kread": (U_amb_live_kr, True, ALPHA_EQ),
        "eq_amb_fixK_Kread": (U_amb_fixK_kr, True, ALPHA_EQ),
        "eq_amb_live_nw15": (U_amb_live_nw, True, ALPHA_EQ),
        "eq_amb_fixK_nw15": (U_amb_fixK_nw, True, ALPHA_EQ),
        "eq_amb_raw_nw15": (U_amb_raw_nw, True, ALPHA_EQ),
        "eq_64d_live_nw15": (U_64d_live_nw, True, ALPHA_EQ),
        "eq_amb_live_cridge": (U_amb_live_rd, True, ALPHA_EQ),
        "eq_amb_fixK_cridge": (U_amb_fixK_rd, True, ALPHA_EQ),
        "eq_amb_raw_cridge": (U_amb_raw_rd, True, ALPHA_EQ),
        "eq_hyb_amb_live_Kread": (U_hyb_live_kr, True, ALPHA_EQ),
        "eq_hyb_amb_live_cridge": (U_hyb_live_rd, True, ALPHA_EQ),
        "eq_bb_only_cridge": (U_bb_rd, True, ALPHA_EQ),
        "eq_aacomp20d_cridge": (U_aa_rd, True, ALPHA_EQ),
        "eq_elem5d_cridge": (U_el_rd, True, ALPHA_EQ),
        "eq_bulk4d_cridge": (U_bk_rd, True, ALPHA_EQ),
        "eq_swapped_amb_live": (U_swapped, True, ALPHA_EQ),
        "eq_shuf_amb_live": (U_shuf, True, ALPHA_EQ),
        "eq_oracle_4": (U_oracle, True, ALPHA_EQ),
    }

    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(repo, dtype=model_dtype).to(device)
    mdl.eval()
    steer_band = compute_depth_layers(int(mdl.config.num_hidden_layers))
    atlas = build_writing_concept_atlas(mdl, tok, steer_band, device)
    prompt_str = format_chat_prompt(tok, BLIND_WRITE_USER)

    print("\n=== RUNNING PROT-P09 BLIND NATURAL WRITING (NATIVE AMBIENT S^212 LIVING LATTICE) ===", flush=True)
    arm_texts: dict[str, list[str]] = {}
    geo_res: dict[str, dict] = {}
    rubric_res: dict[str, dict] = {}
    judge_res: dict[str, dict] = {}
    rub_arrs: dict[str, np.ndarray] = {}
    jdg_arrs: dict[str, np.ndarray] = {}

    for aname, (U_geo, use_eq, a) in arm_specs.items():
        if aname != "unpatched":
            p_geo = np.argmax(U_geo @ V_SIMPLEX.T, axis=1)
            geo_res[aname] = {
                "all_acc": float(np.mean(p_geo == y_test)),
                "remhom_acc": float(np.mean(p_geo[m_rem] == y_test[m_rem])) if np.any(m_rem) else 0.0,
                "unseensf_acc": float(np.mean(p_geo[m_uns] == y_test[m_uns])) if np.any(m_uns) else 0.0,
                "unseensf_per_class": [float(np.mean(p_geo[m_uns & (y_test == c)] == c)) for c in range(4)],
            }
        if aname == "unpatched":
            t0_txt = generate_steered_batch(mdl, tok, prompt_str, atlas, np.zeros((1, 3)), alpha=0.0, device=device, max_new_tokens=90)[0]
            txts = [t0_txt] * len(y_test)
        else:
            U_send = conformal_recenter_s2(U_geo, B_EQ_VEC) if use_eq else U_geo
            txts = []
            for bi in range(0, len(y_test), gen_bs):
                txts.extend(generate_steered_batch(mdl, tok, prompt_str, atlas, U_send[bi : bi + gen_bs], alpha=a, device=device, max_new_tokens=90))
        arm_texts[aname] = txts

        gs = [grade_text_rubric(t) for t in txts]
        p_rub = np.array([g["pred"] for g in gs], dtype=int)
        a_rub = (p_rub == y_test).astype(np.float64)
        rub_arrs[aname] = a_rub
        rubric_res[aname] = {
            "all_acc": float(np.mean(a_rub)),
            "remhom_acc": float(np.mean(a_rub[m_rem])) if np.any(m_rem) else 0.0,
            "unseensf_acc": float(np.mean(a_rub[m_uns])) if np.any(m_uns) else 0.0,
            "unseensf_per_class": [float(np.mean(p_rub[m_uns & (y_test == c)] == c)) for c in range(4)],
            "remhom_per_class": [float(np.mean(p_rub[m_rem & (y_test == c)] == c)) for c in range(4)],
            "pred_dist_0123_unc": [int(np.sum(p_rub == c)) for c in range(4)] + [int(np.sum(p_rub == -1))],
            "unclear_frac": float(np.mean(p_rub == -1)),
            "fluent_frac": float(np.mean([g["fluent"] for g in gs])),
        }

        p_jdg = np.array(run_blind_judge(mdl, tok, txts, device, batch_size=30), dtype=int)
        a_jdg = (p_jdg == y_test).astype(np.float64)
        jdg_arrs[aname] = a_jdg
        judge_res[aname] = {
            "all_acc": float(np.mean(a_jdg)),
            "remhom_acc": float(np.mean(a_jdg[m_rem])) if np.any(m_rem) else 0.0,
            "unseensf_acc": float(np.mean(a_jdg[m_uns])) if np.any(m_uns) else 0.0,
            "unseensf_per_class": [float(np.mean(p_jdg[m_uns & (y_test == c)] == c)) for c in range(4)],
            "remhom_per_class": [float(np.mean(p_jdg[m_rem & (y_test == c)] == c)) for c in range(4)],
            "unclear_frac": float(np.mean(p_jdg == -1)),
        }

        rr, jr = rubric_res[aname], judge_res[aname]
        upc = "/".join(f"{100*x:.0f}" for x in rr["unseensf_per_class"])
        rpc = "/".join(f"{100*x:.0f}" for x in rr["remhom_per_class"])
        geo_s = f"GEO={100*geo_res[aname]['all_acc']:4.1f}%" if aname in geo_res else "GEO= --- "
        print(
            f"  {aname:23s} | {geo_s} | RUB All={100*rr['all_acc']:4.1f}% Rem={100*rr['remhom_acc']:4.1f}% [{rpc:11s}] Uns={100*rr['unseensf_acc']:4.1f}% [{upc:11s}] | "
            f"JDG All={100*jr['all_acc']:4.1f}% Rem={100*jr['remhom_acc']:4.1f}% Uns={100*jr['unseensf_acc']:4.1f}% | flu={100*rr['fluent_frac']:4.0f}%",
            flush=True,
        )

    comp_keys = [
        "eq_64d_live_nw15",
        "eq_amb_raw_nw15",
        "eq_amb_fixK_Kread",
        "eq_amb_raw_cridge",
        "eq_bb_only_cridge",
        "eq_aacomp20d_cridge",
        "eq_elem5d_cridge",
        "eq_bulk4d_cridge",
        "eq_swapped_amb_live",
        "eq_shuf_amb_live",
        "unpatched",
    ]
    paired_out = {}
    focal_arms = (
        "eq_amb_live_nw15",
        "eq_amb_fixK_nw15",
        "eq_amb_live_Kread",
        "eq_amb_live_cridge",
        "eq_hyb_amb_live_Kread",
        "eq_hyb_amb_live_cridge",
    )
    for primary_arm in focal_arms:
        paired_out[primary_arm] = {}
        for split_tag, mask in [("all", np.ones(len(y_test), dtype=bool)), ("unseensf", m_uns), ("remhom", m_rem)]:
            stats_r, stats_j = {}, {}
            pr, pj = [], []
            for ck in comp_keys:
                sr = cluster_paired_test(rub_arrs[primary_arm][mask], rub_arrs[ck][mask], seed=det_seed(primary_arm, split_tag, "rub", ck))
                sj = cluster_paired_test(jdg_arrs[primary_arm][mask], jdg_arrs[ck][mask], seed=det_seed(primary_arm, split_tag, "jdg", ck))
                stats_r[ck], stats_j[ck] = sr, sj
                pr.append(sr["p_two_sided"])
                pj.append(sj["p_two_sided"])
            for ck, pa in zip(comp_keys, holm_adjust(pr)):
                stats_r[ck]["p_holm"] = pa
            for ck, pa in zip(comp_keys, holm_adjust(pj)):
                stats_j[ck]["p_holm"] = pa
            paired_out[primary_arm][split_tag] = {"rubric": stats_r, "judge": stats_j}

    # Log verbatim UnseenSF catalytic hits, explicitly flagging rescues over 64D spectral live sphere!
    unseen_hits = []
    for i, rec in enumerate(test_recs):
        if rec["test_regime"] != "unseen_superfamily":
            continue
        yt = int(y_test[i])
        p_nw = grade_text_rubric(arm_texts["eq_amb_live_nw15"][i])["pred"]
        p_kr = grade_text_rubric(arm_texts["eq_amb_live_Kread"][i])["pred"]
        p_64 = grade_text_rubric(arm_texts["eq_64d_live_nw15"][i])["pred"]
        p_raw = grade_text_rubric(arm_texts["eq_amb_raw_nw15"][i])["pred"]
        if p_nw == yt or p_kr == yt:
            unseen_hits.append({
                "pdb_id": rec["pdb_id"],
                "bio_name": rec["bio_name"],
                "true_func": rec["func_key"],
                "pfam_names": rec["pfam_names"],
                "superfamily_id": rec["superfamily_id"],
                "rescued_over_64d": bool(p_64 != yt),
                "rescued_over_raw_static": bool(p_raw != yt),
                "amb_live_nw15_pred": p_nw,
                "amb_live_Kread_pred": p_kr,
                "spec_64d_pred": p_64,
                "raw_nw15_pred": p_raw,
                "amb_live_nw15_text": arm_texts["eq_amb_live_nw15"][i],
                "amb_live_Kread_text": arm_texts["eq_amb_live_Kread"][i],
                "spec_64d_text": arm_texts["eq_64d_live_nw15"][i],
                "swapped_text": arm_texts["eq_swapped_amb_live"][i],
            })

    r64 = [h for h in unseen_hits if h["rescued_over_64d"]]
    rraw = [h for h in unseen_hits if h["rescued_over_raw_static"]]
    print(f"\n[PROT-P09 UnseenSF Hits] {len(unseen_hits)}/{int(m_uns.sum())} unseen catalytic superfamilies hit ({len(r64)} rescued over 64D spectral live; {len(rraw)} rescued over Raw Static)!", flush=True)
    for c in range(4):
        fk = FUNC_KEYS[c]
        sub = [h for h in r64 if h["true_func"] == fk]
        for row in sub[:2]:
            txt = row["amb_live_nw15_text"] if row["amb_live_nw15_pred"] == c else row["amb_live_Kread_text"]
            print(f"  [RESCUE {fk:21s}] {row['pdb_id']} ({row['bio_name'][:34]}) -> {txt[:140]}")

    out_payload = {
        "experiment": "PROT-P09 Stage 2 — Native Ambient-Space Living Coherence-Capital Sphere Writing (S^{212} & S^{618})",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "device": dev_name,
        "model_repo": repo,
        "seal_audit": s1["seal_audit"],
        "locked_ambient_cfg": s1["locked_ambient_cfg"],
        "sf_cv5_ridge_log": cv_log,
        "pure_3d_geo_results": geo_res,
        "rubric_results": rubric_res,
        "judge_results": judge_res,
        "paired_tests": paired_out,
        "unseen_catalytic_hits": unseen_hits,
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = OUT_DIR / "stage2_ambient_clr_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Done] PROT-P09 Stage 2 saved to {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""PROT-P10 Stage 2: Blind Natural Multi-Sentence Biological Writing from Multi-Shell Active-Pocket
Multipole, Hol Helix-Dipole & Apolar/Polar Cavity Ambient Living Spheres (dK/dt != 0 on S^{316}).

Direct head-to-head comparison against PROT-P09 (213D native ambient living sphere) and matched
Fixed-K, Raw Static, Layer-2 PocketShell-only, Backbone, Amino-Acid Sequence (20D), Elemental (5D),
Bulk (4D), Swapped, Shuffled, and Oracle controls on the EXACT sealed 100% domain-verified catalytic
cohort (448 CAL -> 120 TEST: 33 RemHom + 87 UnseenSF) using Qwen/Qwen2.5-3B-Instruct and the locked
Pure-English Conformal Equalized Writing Basins (b_eq, alpha = 0.70 from PROT-P06).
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

from experiments.protein_fold_manifold.run_ambient_clr_writing import (
    build_sf_grouped_folds,
    fit_centered_ridge_unit_simplex_sf_cv5,
    kreadout_unit_simplex,
)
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
OUT_DIR = ROOT / "results" / "protein_pocketshell_ambient"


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
    s1 = json.loads((OUT_DIR / "stage1_pocketshell_summary.json").read_text())
    cal_recs = meta["cal_records"]
    test_recs = meta["test_records"]
    cal_sfs = [r["superfamily_id"] for r in cal_recs]
    cal_folds = build_sf_grouped_folds(cal_sfs, n_folds=5)

    b = dict(np.load(OUT_DIR / "pocketshell_ambient_bundle.npz"))
    y_cal = b["y_cal"].astype(int)
    y_test = b["y_test"].astype(int)
    reg_test = np.array([r["test_regime"] for r in test_recs])
    m_rem = reg_test == "twilight_remote_homolog"
    m_uns = reg_test == "unseen_superfamily"

    print(
        f"[PROT-P10 Stage 2] Device: {dev_name} | model={repo} | CAL={len(y_cal)} -> "
        f"100% Catalytic TEST={len(y_test)} (RemHom={int(m_rem.sum())}, UnseenSF={int(m_uns.sum())})",
        flush=True,
    )

    cv_log: dict[str, dict] = {}

    def _crd(name: str, Zc: np.ndarray, Zt: np.ndarray) -> np.ndarray:
        u, lam, cv = fit_centered_ridge_unit_simplex_sf_cv5(Zc.astype(np.float64), y_cal, Zt.astype(np.float64), cal_folds)
        cv_log[name] = {"sf_cv5_lam": lam, "sf_cv5_cal_acc": cv}
        return u

    # PROT-P10 Native S^316 Multi-Shell Pocket Multipole Ambient Living Spheres (ZERO learned weights!)
    U_p10_live_nw = fit_spherical_nw_simplex(b["U_p10_cal_live"].astype(np.float64), y_cal, b["U_p10_test_live"].astype(np.float64), k=15, tau=0.08)
    U_p10_fix_nw = fit_spherical_nw_simplex(b["U_p10_cal_fix"].astype(np.float64), y_cal, b["U_p10_test_fix"].astype(np.float64), k=15, tau=0.08)
    U_p10_live_kr = kreadout_unit_simplex(b["nb_p10_live"], b["W_p10_live"], y_cal)
    U_p10_fix_kr = kreadout_unit_simplex(b["nb_p10_fix"], b["W_p10_fix"], y_cal)
    U_p10_raw_nw = fit_spherical_nw_simplex(b["Xfull_cal"].astype(np.float64), y_cal, b["Xfull_test"].astype(np.float64), k=15, tau=0.08)
    U_sh_live_nw = fit_spherical_nw_simplex(b["U_sh_cal_live"].astype(np.float64), y_cal, b["U_sh_test_live"].astype(np.float64), k=15, tau=0.08)

    # Direct head-to-head PROT-P09 (213D) ambient living champion
    U_p09_live_nw = fit_spherical_nw_simplex(b["U_p09_cal_live"].astype(np.float64), y_cal, b["U_p09_test_live"].astype(np.float64), k=15, tau=0.08)

    # Matched physical, sequence, shuffle, swap & oracle controls
    U_bb_rd = _crd("bb_only_cridge", b["Xbb_cal"], b["Xbb_test"])
    U_aa_rd = _crd("aacomp20d_cridge", b["Xaa_cal"], b["Xaa_test"])
    U_el_rd = _crd("elem5d_cridge", b["Xel_cal"], b["Xel_test"])
    U_bk_rd = _crd("bulk4d_cridge", b["Xbk_cal"], b["Xbk_test"])

    rng = np.random.default_rng(SEED + 77)
    y_shuf = y_cal[rng.permutation(len(y_cal))]
    U_shuf = kreadout_unit_simplex(b["nb_p10_live"], b["W_p10_live"], y_shuf)
    R_cyc = 0.75 * (V_SIMPLEX.T @ V_SIMPLEX[[1, 2, 3, 0]])
    U_swapped = U_p10_live_kr @ R_cyc
    U_oracle = V_SIMPLEX[y_test]

    arm_specs: dict[str, tuple[np.ndarray, bool, float]] = {
        "unpatched": (np.zeros_like(U_oracle), False, 0.0),
        "eq_p10_amb_live_nw15": (U_p10_live_nw, True, ALPHA_EQ),
        "eq_p10_amb_fixK_nw15": (U_p10_fix_nw, True, ALPHA_EQ),
        "eq_p10_amb_live_Kread": (U_p10_live_kr, True, ALPHA_EQ),
        "eq_p10_amb_fixK_Kread": (U_p10_fix_kr, True, ALPHA_EQ),
        "eq_p10_raw_nw15": (U_p10_raw_nw, True, ALPHA_EQ),
        "eq_p10_shell_only_live": (U_sh_live_nw, True, ALPHA_EQ),
        "eq_p09_amb_live_nw15": (U_p09_live_nw, True, ALPHA_EQ),
        "eq_bb_only_cridge": (U_bb_rd, True, ALPHA_EQ),
        "eq_aacomp20d_cridge": (U_aa_rd, True, ALPHA_EQ),
        "eq_elem5d_cridge": (U_el_rd, True, ALPHA_EQ),
        "eq_bulk4d_cridge": (U_bk_rd, True, ALPHA_EQ),
        "eq_swapped_p10_live": (U_swapped, True, ALPHA_EQ),
        "eq_shuf_p10_live": (U_shuf, True, ALPHA_EQ),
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

    print("\n=== RUNNING PROT-P10 BLIND NATURAL WRITING (MULTI-SHELL POCKET MULTIPOLE AMBIENT S^316) ===", flush=True)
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
        "eq_p09_amb_live_nw15",
        "eq_p10_raw_nw15",
        "eq_bb_only_cridge",
        "eq_aacomp20d_cridge",
        "eq_elem5d_cridge",
        "eq_bulk4d_cridge",
        "eq_swapped_p10_live",
        "eq_shuf_p10_live",
        "unpatched",
    ]
    paired_out = {}
    focal_arms = (
        "eq_p10_amb_live_nw15",
        "eq_p10_amb_fixK_nw15",
        "eq_p10_amb_live_Kread",
        "eq_p10_amb_fixK_Kread",
        "eq_p10_shell_only_live",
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

    # Log verbatim UnseenSF hits & rescues over P09 (especially Redox & Proteases!)
    unseen_hits = []
    for i, rec in enumerate(test_recs):
        if rec["test_regime"] != "unseen_superfamily":
            continue
        yt = int(y_test[i])
        p_nw = grade_text_rubric(arm_texts["eq_p10_amb_live_nw15"][i])["pred"]
        p_kr = grade_text_rubric(arm_texts["eq_p10_amb_live_Kread"][i])["pred"]
        p_09 = grade_text_rubric(arm_texts["eq_p09_amb_live_nw15"][i])["pred"]
        if p_nw == yt or p_kr == yt:
            unseen_hits.append({
                "pdb_id": rec["pdb_id"],
                "bio_name": rec["bio_name"],
                "true_func": rec["func_key"],
                "pfam_names": rec["pfam_names"],
                "superfamily_id": rec["superfamily_id"],
                "rescued_over_p09": bool(p_09 != yt),
                "p10_live_nw15_pred": p_nw,
                "p10_live_Kread_pred": p_kr,
                "p09_live_nw15_pred": p_09,
                "p10_live_nw15_text": arm_texts["eq_p10_amb_live_nw15"][i],
                "p10_live_Kread_text": arm_texts["eq_p10_amb_live_Kread"][i],
                "p09_live_nw15_text": arm_texts["eq_p09_amb_live_nw15"][i],
                "swapped_text": arm_texts["eq_swapped_p10_live"][i],
            })
    r09 = [h for h in unseen_hits if h["rescued_over_p09"]]
    print(f"\n[PROT-P10 UnseenSF Hits] {len(unseen_hits)}/{int(m_uns.sum())} unseen catalytic superfamilies hit ({len(r09)} newly rescued over P09)!", flush=True)
    for row in r09[:10]:
        txt = row["p10_live_nw15_text"] if row["p10_live_nw15_pred"] == FUNC_KEYS.index(row["true_func"]) else row["p10_live_Kread_text"]
        print(f"  [RESCUE {row['true_func']:21s}] {row['pdb_id']} ({row['bio_name'][:34]}) -> {txt[:140]}")

    out_payload = {
        "experiment": "PROT-P10 Stage 2 — Multi-Shell Active-Pocket Multipole & Hol Helix-Dipole Ambient Living Sphere Writing",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "device": dev_name,
        "model_repo": repo,
        "seal_audit": s1["seal_audit"],
        "locked_fusion": s1["locked_fusion"],
        "locked_ambient_cfg": s1["locked_ambient_cfg"],
        "sf_cv5_ridge_log": cv_log,
        "pure_3d_geo_results": geo_res,
        "rubric_results": rubric_res,
        "judge_results": judge_res,
        "paired_tests": paired_out,
        "unseen_catalytic_hits": unseen_hits,
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = OUT_DIR / "stage2_pocketshell_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Done] PROT-P10 Stage 2 saved to {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

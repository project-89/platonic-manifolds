#!/usr/bin/env python3
"""PROT-P07 Stage 2: Blind Natural Multi-Sentence Biological Writing on 100% Domain-Verified
Catalytic Single-Domain Proteins (Zero Non-Catalytic Accessory Domains!).

Evaluates our Pure-Physics Living Coherence-Capital Sphere (Live Bessel CLR dK/dt != 0 vs
Settled vs Static dK/dt = 0 vs Dual-Channel Living Sphere vs Zero-Weight Live NW15) and
Raw 527D / PhysField-Only 121D physics under the locked Pure-English Conformal Equalized
Writing Basins (b_eq, alpha = 0.70 from PROT-P06) AND uncentered (b = 0, alpha = 0.60)
controls across ALL 120 held-out 100% domain-verified catalytic TEST proteins (RemHom + UnseenSF)!

STRICT SCIENTIFIC CONTRACT:
  - ZERO neural networks in the substrate, ZERO amino-acid sequence letters, ZERO residue names
    (resName_err = 0.00e+00), ZERO HETATM ligands/metals/cofactors (HETATM = 0)!
  - ZERO shared SCOP/CATH/ECOD_H/SCOP2/Pfam between CAL and UnseenSF TEST!
  - ZERO pairs >= 28% exact sequence identity between CAL and TEST!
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

try:
    from experiments.protein_fold_manifold.run_scaled_writing import (
        BLIND_WRITE_USER,
        FUNC_KEYS,
        V_SIMPLEX,
        build_writing_concept_atlas,
        cluster_paired_test,
        compute_depth_layers,
        det_seed,
        fit_ridge_unit_simplex_cv5,
        fit_spherical_nw_simplex,
        fit_stiefel_unit_simplex,
        format_chat_prompt,
        generate_steered_batch,
        grade_text_rubric,
        holm_adjust,
        run_blind_judge,
    )
    from experiments.protein_fold_manifold.run_equalized_basin_writing import (
        ALPHA_EQ,
        ALPHA_ORIG,
        B_EQ_VEC,
        conformal_recenter_s2,
    )
except ImportError:
    from run_scaled_writing import (
        BLIND_WRITE_USER,
        FUNC_KEYS,
        V_SIMPLEX,
        build_writing_concept_atlas,
        cluster_paired_test,
        compute_depth_layers,
        det_seed,
        fit_ridge_unit_simplex_cv5,
        fit_spherical_nw_simplex,
        fit_stiefel_unit_simplex,
        format_chat_prompt,
        generate_steered_batch,
        grade_text_rubric,
        holm_adjust,
        run_blind_judge,
    )
    from run_equalized_basin_writing import (
        ALPHA_EQ,
        ALPHA_ORIG,
        B_EQ_VEC,
        conformal_recenter_s2,
    )

SEED = 20261231
OUT_DIR = ROOT / "results" / "protein_catalytic_domain"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    args = ap.parse_args()

    t0 = time.time()
    in_dir = OUT_DIR if args.local else Path("/content/prot_p07_in")
    out_dir = OUT_DIR if args.local else Path("/content/prot_p07_out")
    out_dir.mkdir(parents=True, exist_ok=True)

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
        gen_bs = 24
    else:
        device = torch.device("cpu")
        model_dtype = torch.float32
        dev_name = "CPU"
        gen_bs = 12

    repo = args.model
    meta = json.loads((in_dir / "catalytic_cohort_metadata.json").read_text())
    test_recs = meta["test_records"]
    seal_audit = meta["seal_audit"]
    b = dict(np.load(in_dir / "catalytic_physfield_bundle.npz"))
    y_cal = b["y_cal"].astype(int)
    y_test = b["y_test"].astype(int)
    reg_test = np.array([r["test_regime"] for r in test_recs])
    m_rem = reg_test == "twilight_remote_homolog"
    m_uns = reg_test == "unseen_superfamily"

    print(
        f"[PROT-P07 Stage 2] Device: {dev_name} | model={repo} | CAL={len(y_cal)} -> "
        f"100% Catalytic TEST={len(y_test)} (RemHom={int(m_rem.sum())}, UnseenSF={int(m_uns.sum())})",
        flush=True,
    )

    cv_log: dict[str, dict] = {}

    def _rd(name: str, Zc: np.ndarray, yc: np.ndarray, Zt: np.ndarray) -> np.ndarray:
        u, lam, cv = fit_ridge_unit_simplex_cv5(Zc.astype(np.float64), yc, Zt.astype(np.float64))
        cv_log[name] = {"cv5_lam": lam, "cv5_cal_acc": cv}
        return u

    U_live_st, st_meta = fit_stiefel_unit_simplex(b["Z_un_cal_live"].astype(np.float64), y_cal, b["Z_un_test_live"].astype(np.float64))
    U_set_st, _ = fit_stiefel_unit_simplex(b["Z_un_cal_set"].astype(np.float64), y_cal, b["Z_un_test_set"].astype(np.float64))
    U_stat_st, _ = fit_stiefel_unit_simplex(b["Z_un_cal_stat"].astype(np.float64), y_cal, b["Z_un_test_stat"].astype(np.float64))
    U_dual_live_st, _ = fit_stiefel_unit_simplex(b["Z_dual_cal_live"].astype(np.float64), y_cal, b["Z_dual_test_live"].astype(np.float64))
    U_live_nw15 = fit_spherical_nw_simplex(b["Z_un_cal_live"].astype(np.float64), y_cal, b["Z_un_test_live"].astype(np.float64), k=15, tau=0.08)

    U_raw_st, _ = fit_stiefel_unit_simplex(b["Xuni_cal"].astype(np.float64), y_cal, b["Xuni_test"].astype(np.float64))
    U_phys_st, _ = fit_stiefel_unit_simplex(b["Xph_cal"].astype(np.float64), y_cal, b["Xph_test"].astype(np.float64))
    U_raw_rd = _rd("raw_ridge", b["Xuni_cal"], y_cal, b["Xuni_test"])
    U_phys_rd = _rd("phys_only_ridge", b["Xph_cal"], y_cal, b["Xph_test"])
    U_bb_rd = _rd("bb_only_ridge", b["Xbb_cal"], y_cal, b["Xbb_test"])
    U_el_rd = _rd("elem5d_ridge", b["Xel_cal"], y_cal, b["Xel_test"])
    U_bk_rd = _rd("bulk4d_ridge", b["Xbk_cal"], y_cal, b["Xbk_test"])
    U_aa_rd = _rd("aacomp20d_ridge", b["Xaa_cal"], y_cal, b["Xaa_test"])

    rng = np.random.default_rng(SEED + 77)
    U_shuf, _ = fit_stiefel_unit_simplex(b["Z_un_cal_live"].astype(np.float64), y_cal[rng.permutation(len(y_cal))], b["Z_un_test_live"].astype(np.float64))
    R_cyc = 0.75 * (V_SIMPLEX.T @ V_SIMPLEX[[1, 2, 3, 0]])
    U_swapped = U_live_st @ R_cyc
    U_oracle = V_SIMPLEX[y_test]

    arm_specs: dict[str, tuple[np.ndarray, bool, float]] = {
        "unpatched": (np.zeros_like(U_oracle), False, 0.0),
        "orig_live_stief": (U_live_st, False, ALPHA_ORIG),
        "orig_raw_ridge": (U_raw_rd, False, ALPHA_ORIG),
        "eq_live_stief": (U_live_st, True, ALPHA_EQ),
        "eq_set_stief": (U_set_st, True, ALPHA_EQ),
        "eq_stat_stief": (U_stat_st, True, ALPHA_EQ),
        "eq_dual_live_stief": (U_dual_live_st, True, ALPHA_EQ),
        "eq_live_nw15": (U_live_nw15, True, ALPHA_EQ),
        "eq_raw_stief": (U_raw_st, True, ALPHA_EQ),
        "eq_raw_ridge": (U_raw_rd, True, ALPHA_EQ),
        "eq_phys_only_stief": (U_phys_st, True, ALPHA_EQ),
        "eq_phys_only_ridge": (U_phys_rd, True, ALPHA_EQ),
        "eq_bb_only_ridge": (U_bb_rd, True, ALPHA_EQ),
        "eq_elem5d_ridge": (U_el_rd, True, ALPHA_EQ),
        "eq_bulk4d_ridge": (U_bk_rd, True, ALPHA_EQ),
        "eq_aacomp20d_ridge": (U_aa_rd, True, ALPHA_EQ),
        "eq_swapped_live": (U_swapped, True, ALPHA_EQ),
        "eq_shuf_live": (U_shuf, True, ALPHA_EQ),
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

    print("\n=== RUNNING BLIND NATURAL WRITING ON 100% DOMAIN-VERIFIED CATALYTIC PROTEINS ===", flush=True)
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

        p_jdg = np.array(run_blind_judge(mdl, tok, txts, device, batch_size=24), dtype=int)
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
            f"  {aname:20s} | {geo_s} | RUB All={100*rr['all_acc']:4.1f}% Rem={100*rr['remhom_acc']:4.1f}% [{rpc}] Uns={100*rr['unseensf_acc']:4.1f}% [{upc}] | "
            f"JDG All={100*jr['all_acc']:4.1f}% Rem={100*jr['remhom_acc']:4.1f}% Uns={100*jr['unseensf_acc']:4.1f}% | flu={100*rr['fluent_frac']:4.0f}%",
            flush=True,
        )

    comp_keys = [
        "eq_stat_stief",
        "eq_set_stief",
        "eq_bb_only_ridge",
        "eq_elem5d_ridge",
        "eq_bulk4d_ridge",
        "eq_aacomp20d_ridge",
        "eq_swapped_live",
        "eq_shuf_live",
        "unpatched",
    ]
    paired_out = {}
    for primary_arm in ("eq_raw_ridge", "eq_live_stief", "eq_raw_stief", "eq_dual_live_stief", "eq_live_nw15", "eq_phys_only_stief", "eq_phys_only_ridge", "orig_raw_ridge", "orig_live_stief"):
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

    # Showcase verbatim UnseenSF catalytic hits across all 4 biological jobs!
    unseen_hits = []
    for i, rec in enumerate(test_recs):
        if rec["test_regime"] != "unseen_superfamily":
            continue
        yt = int(y_test[i])
        p_raw = grade_text_rubric(arm_texts["eq_raw_ridge"][i])["pred"]
        p_liv = grade_text_rubric(arm_texts["eq_live_stief"][i])["pred"]
        if p_raw == yt or p_liv == yt:
            unseen_hits.append({
                "pdb_id": rec["pdb_id"],
                "bio_name": rec["bio_name"],
                "true_func": rec["func_key"],
                "pfam_names": rec["pfam_names"],
                "superfamily_id": rec["superfamily_id"],
                "eq_raw_ridge_pred": p_raw,
                "eq_live_stief_pred": p_liv,
                "eq_raw_ridge_text": arm_texts["eq_raw_ridge"][i],
                "eq_live_stief_text": arm_texts["eq_live_stief"][i],
                "eq_swapped_text": arm_texts["eq_swapped_live"][i],
            })
    print(f"\n[Verified Catalytic UnseenSF Hits] {len(unseen_hits)}/{int(m_uns.sum())} completely unseen catalytic superfamilies described accurately!", flush=True)
    for c in range(4):
        fk = FUNC_KEYS[c]
        sub = [h for h in unseen_hits if h["true_func"] == fk]
        for row in sub[:2]:
            txt = row["eq_live_stief_text"] if row["eq_live_stief_pred"] == c else row["eq_raw_ridge_text"]
            print(f"  [HIT {fk:21s}] {row['pdb_id']} ({row['bio_name'][:34]} | Pfam={row['pfam_names'][:1]}) -> {txt[:150]}")

    out_payload = {
        "experiment": "PROT-P07 Stage 2 — 100% Domain-Verified Catalytic Single-Domain Natural Biological Writing",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "device": dev_name,
        "model_repo": repo,
        "seal_audit": seal_audit,
        "stiefel_meta": st_meta,
        "cv5_ridge_log": cv_log,
        "pure_3d_geo_results": geo_res,
        "rubric_results": rubric_res,
        "judge_results": judge_res,
        "paired_tests": paired_out,
        "unseen_catalytic_hits": unseen_hits,
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = out_dir / "stage2_catalytic_writing_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Done] PROT-P07 Stage 2 saved to {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

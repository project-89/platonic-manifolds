#!/usr/bin/env python3
"""PROT-P05 Stage 2: Size-Matched ([65..310 aa]) & Narrow-GO Scaled Calibration Pool
-> Blind Natural Multi-Sentence Biological Writing on Locked PROT-P02/P03/P04 TEST120.

Directly tests whether removing the PROT-P04 domain-size (252 aa vs 178 aa) & EC:1 breadth
mismatch allows scaling N_cal on strictly [65..310 aa], narrow-GO, quadruple-sealed crystal
& NMR domains to lift BOTH:
  1. Living Coherence-Capital Sphere (dK/dt != 0) zero-stretch Stiefel (Unified & Dual-Channel),
     zero-weight local NW15, and CAL-calibrated local-plus-global Living Hybrid!
  2. Raw 527D physics Stiefel & CV5-Ridge (testing whether size-matching rescues Raw Stiefel
     from its PROT-P04 30.8% collapse and pushes UnseenSF above the small-160 baseline!).

STRICT SCIENTIFIC CONTRACT:
  - ZERO neural networks in the substrate, ZERO residue names, ZERO HETATM ligands/metals,
    ZERO amino-acid sequence letters in the 3D physics features!
  - Every steered arm is unit-normalized onto S^2 (||u|| == 1.0) at identical oracle alpha!
"""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import re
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
        calibrate_oracle_alpha,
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
except ImportError:
    from run_scaled_writing import (
        BLIND_WRITE_USER,
        FUNC_KEYS,
        V_SIMPLEX,
        build_writing_concept_atlas,
        calibrate_oracle_alpha,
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

SEED = 20261230
IN_DIR = Path("/content/prot_p05_in")
OUT_DIR = Path("/content/prot_p05_out")


def fit_living_hybrid_simplex(
    Z_cal: np.ndarray,
    y_cal: np.ndarray,
    Z_test: np.ndarray,
    U_stief: np.ndarray,
    U_nw15: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Zero-parameter CAL-calibrated local-plus-global Living Sphere blend on S^2!

    Uses ONLY top-5 leave-self-out cosine similarity on CAL to define natural geometric
    neighborhood density (median & std). High local density (RemHom) leans toward sharp
    local NW15; uncharted fold regions (UnseenSF) lean toward global zero-stretch Stiefel!
    """
    S_cc = Z_cal @ Z_cal.T
    np.fill_diagonal(S_cc, -2.0)
    top5_cal = np.sort(S_cc, axis=1)[:, -5:].mean(axis=1)
    med_c = float(np.median(top5_cal))
    sd_c = max(float(np.std(top5_cal)), 1e-4)

    S_tc = Z_test @ Z_cal.T
    top5_test = np.sort(S_tc, axis=1)[:, -5:].mean(axis=1)
    z_sc = np.clip((top5_test - med_c) / sd_c, -6.0, 6.0)
    beta = 1.0 / (1.0 + np.exp(-z_sc))  # in (0, 1), purely geometric!

    U_h = beta[:, None] * U_nw15 + (1.0 - beta[:, None]) * U_stief
    U_h /= np.maximum(np.linalg.norm(U_h, axis=1, keepdims=True), 1e-12)
    return U_h, {
        "cal_top5_median": med_c,
        "cal_top5_std": sd_c,
        "test_beta_mean": float(np.mean(beta)),
        "test_beta_min": float(np.min(beta)),
        "test_beta_max": float(np.max(beta)),
    }


def build_arms_p05(b: dict, y_cal: np.ndarray, y_test: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    y_cal_160 = b["y_cal_160"].astype(int)
    cv_log: dict[str, dict] = {}

    def _rd(name: str, Zc: np.ndarray, yc: np.ndarray, Zt: np.ndarray) -> np.ndarray:
        u, lam, cv = fit_ridge_unit_simplex_cv5(Zc.astype(np.float64), yc, Zt.astype(np.float64))
        cv_log[name] = {"cv5_lam": lam, "cv5_cal_acc": cv}
        return u

    # Small N_cal = 160 exact baselines
    U_s160_set_st, _ = fit_stiefel_unit_simplex(b["Z_un_cal_set_160"].astype(np.float64), y_cal_160, b["Z_un_test_set_160"].astype(np.float64))
    U_s160_raw_st, _ = fit_stiefel_unit_simplex(b["Xuni_cal_160"].astype(np.float64), y_cal_160, b["Xuni_test_160"].astype(np.float64))
    U_s160_raw_rd = _rd("small160_uni_raw_ridge", b["Xuni_cal_160"], y_cal_160, b["Xuni_test_160"])

    # Size-matched N_cal = N_max living-lattice ZeroNN spheres + hybrid + raw + controls!
    Z_un_c_live, Z_un_t_live = b["Z_un_cal_live"].astype(np.float64), b["Z_un_test_live"].astype(np.float64)
    U_sm_live_st, st_meta = fit_stiefel_unit_simplex(Z_un_c_live, y_cal, Z_un_t_live)
    U_sm_set_st, _ = fit_stiefel_unit_simplex(b["Z_un_cal_set"].astype(np.float64), y_cal, b["Z_un_test_set"].astype(np.float64))
    U_sm_stat_st, _ = fit_stiefel_unit_simplex(b["Z_un_cal_stat"].astype(np.float64), y_cal, b["Z_un_test_stat"].astype(np.float64))
    U_sm_dual_live_st, _ = fit_stiefel_unit_simplex(b["Z_dual_cal_live"].astype(np.float64), y_cal, b["Z_dual_test_live"].astype(np.float64))
    U_sm_live_nw15 = fit_spherical_nw_simplex(Z_un_c_live, y_cal, Z_un_t_live, k=15, tau=0.08)
    U_sm_hybrid, hyb_meta = fit_living_hybrid_simplex(Z_un_c_live, y_cal, Z_un_t_live, U_sm_live_st, U_sm_live_nw15)

    U_sm_raw_st, _ = fit_stiefel_unit_simplex(b["Xuni_cal"].astype(np.float64), y_cal, b["Xuni_test"].astype(np.float64))
    U_sm_raw_rd = _rd("sm_uni_raw_ridge", b["Xuni_cal"], y_cal, b["Xuni_test"])
    U_sm_bb_rd = _rd("sm_bb_only_ridge", b["Xbb_cal"], y_cal, b["Xbb_test"])
    U_sm_ph_rd = _rd("sm_phys_only_ridge", b["Xph_cal"], y_cal, b["Xph_test"])
    U_sm_el_rd = _rd("sm_elem5d_ridge", b["Xel_cal"], y_cal, b["Xel_test"])
    U_sm_bk_rd = _rd("sm_bulk4d_ridge", b["Xbk_cal"], y_cal, b["Xbk_test"])
    U_sm_aa_rd = _rd("sm_aacomp20d_ridge", b["Xaa_cal"], y_cal, b["Xaa_test"])

    rng = np.random.default_rng(SEED + 105)
    U_shuf, _ = fit_stiefel_unit_simplex(Z_un_c_live, y_cal[rng.permutation(len(y_cal))], Z_un_t_live)
    R_cyc = 0.75 * (V_SIMPLEX.T @ V_SIMPLEX[[1, 2, 3, 0]])
    U_swapped = U_sm_live_st @ R_cyc
    U_oracle = V_SIMPLEX[y_test]

    arms = {
        "unpatched": np.zeros_like(U_oracle),
        "small160_uni_set_stief": U_s160_set_st,
        "small160_uni_raw_stief": U_s160_raw_st,
        "small160_uni_raw_ridge": U_s160_raw_rd,
        "sm_uni_live_stief": U_sm_live_st,
        "sm_uni_set_stief": U_sm_set_st,
        "sm_uni_stat_stief": U_sm_stat_st,
        "sm_dual_live_stief": U_sm_dual_live_st,
        "sm_uni_live_nw15": U_sm_live_nw15,
        "sm_live_hybrid": U_sm_hybrid,
        "sm_uni_raw_stief": U_sm_raw_st,
        "sm_uni_raw_ridge": U_sm_raw_rd,
        "sm_bb_only_ridge": U_sm_bb_rd,
        "sm_phys_only_ridge": U_sm_ph_rd,
        "sm_elem5d_ridge": U_sm_el_rd,
        "sm_bulk4d_ridge": U_sm_bk_rd,
        "sm_aacomp20d_ridge": U_sm_aa_rd,
        "swapped_sm": U_swapped,
        "shuf_sm": U_shuf,
        "oracle_4": U_oracle,
    }
    st_meta["cv5_ridge_log"] = cv_log
    st_meta["hybrid_meta"] = hyb_meta
    return arms, st_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--models", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    if args.local:
        in_dir = ROOT / "results" / "protein_sizematched_manifold"
        out_dir = in_dir
    else:
        in_dir = IN_DIR
        out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        dev_name = f"{torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB)"
        default_models = (
            ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "allenai/OLMo-2-1124-7B-Instruct"]
            if vram_gb >= 20.0
            else ["Qwen/Qwen2.5-3B-Instruct"]
        )
        gen_bs = 40 if vram_gb >= 35.0 else 24
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        model_dtype = torch.bfloat16
        dev_name = "Apple Silicon MPS (64 GB unified)"
        default_models = ["Qwen/Qwen2.5-3B-Instruct"]
        gen_bs = 24
    else:
        device = torch.device("cpu")
        model_dtype = torch.float32
        dev_name = "CPU"
        default_models = ["Qwen/Qwen2.5-3B-Instruct"]
        gen_bs = 12

    model_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else default_models
    print(f"[PROT-P05 Stage 2] Device: {dev_name}, dtype={model_dtype} | models={model_list} | gen_bs={gen_bs}", flush=True)

    meta = json.loads((in_dir / "sizematched_cohort_metadata.json").read_text())
    test_recs = meta["test_records"]
    seal_audit = meta["seal_audit"]
    b = dict(np.load(in_dir / "sizematched_physfield_bundle.npz"))
    y_cal = b["y_cal"].astype(int)
    y_test = b["y_test"].astype(int)
    reg_test = np.array([r["test_regime"] for r in test_recs])

    # Exact same 120-protein held-out panel as PROT-P03 & PROT-P04!
    rem_pos = np.where(reg_test == "twilight_remote_homolog")[0].tolist()
    uns_pos = []
    for c in range(4):
        uns_pos.extend(np.where((y_test == c) & (reg_test == "unseen_superfamily"))[0][:20].tolist())
    panel_pos = np.array(rem_pos + uns_pos, dtype=int)
    y_panel = y_test[panel_pos]
    m_rem = np.arange(len(panel_pos)) < len(rem_pos)
    m_uns = ~m_rem
    print(
        f"[Panel] Size-Matched N_cal={len(y_cal)} (CAL med={seal_audit['cal_all_len_median']:.1f} vs TEST med={seal_audit['test_len_median']:.1f}) "
        f"-> Locked TEST120 (RemHom={int(m_rem.sum())}, UnseenSF={int(m_uns.sum())})",
        flush=True,
    )

    arms, stief_meta = build_arms_p05(b, y_cal, y_test)

    per_model_results = {}
    all_model_texts: dict[str, dict[str, list[str]]] = {}

    for repo in model_list:
        tm = time.time()
        print(f"\n==================== LOADING {repo} ====================", flush=True)
        tok = AutoTokenizer.from_pretrained(repo)
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(repo, dtype=model_dtype).to(device)
        mdl.eval()
        steer_band = compute_depth_layers(int(mdl.config.num_hidden_layers))
        print(f"[Model] {repo} ({mdl.config.num_hidden_layers}L, band={steer_band})", flush=True)

        atlas = build_writing_concept_atlas(mdl, tok, steer_band, device)
        prompt_str = format_chat_prompt(tok, BLIND_WRITE_USER)
        alpha, oracle_log = calibrate_oracle_alpha(mdl, tok, prompt_str, atlas, device)

        arm_texts: dict[str, list[str]] = {}
        rubric_res: dict[str, dict] = {}
        judge_res: dict[str, dict] = {}
        rub_arrs: dict[str, np.ndarray] = {}
        jdg_arrs: dict[str, np.ndarray] = {}

        for aname, U_full in arms.items():
            if aname == "unpatched":
                t0_txt = generate_steered_batch(mdl, tok, prompt_str, atlas, np.zeros((1, 3)), alpha=0.0, device=device, max_new_tokens=90)[0]
                txts = [t0_txt] * len(panel_pos)
            else:
                U_sub = U_full[panel_pos]
                txts = []
                for bi in range(0, len(panel_pos), gen_bs):
                    txts.extend(generate_steered_batch(mdl, tok, prompt_str, atlas, U_sub[bi : bi + gen_bs], alpha=alpha, device=device, max_new_tokens=90))
            arm_texts[aname] = txts

            gs = [grade_text_rubric(t) for t in txts]
            p_rub = np.array([g["pred"] for g in gs], dtype=int)
            a_rub = (p_rub == y_panel).astype(np.float64)
            rub_arrs[aname] = a_rub
            rubric_res[aname] = {
                "all120_acc": float(np.mean(a_rub)),
                "remhom40_acc": float(np.mean(a_rub[m_rem])),
                "unseensf80_acc": float(np.mean(a_rub[m_uns])),
                "unseensf_per_class": [float(np.mean(p_rub[m_uns & (y_panel == c)] == c)) for c in range(4)],
                "remhom_per_class": [float(np.mean(p_rub[m_rem & (y_panel == c)] == c)) for c in range(4)],
                "all120_per_class": [float(np.mean(p_rub[y_panel == c] == c)) for c in range(4)],
                "unclear_frac": float(np.mean(p_rub == -1)),
                "fluent_frac": float(np.mean([g["fluent"] for g in gs])),
            }

            p_jdg = np.array(run_blind_judge(mdl, tok, txts, device, batch_size=24), dtype=int)
            a_jdg = (p_jdg == y_panel).astype(np.float64)
            jdg_arrs[aname] = a_jdg
            judge_res[aname] = {
                "all120_acc": float(np.mean(a_jdg)),
                "remhom40_acc": float(np.mean(a_jdg[m_rem])),
                "unseensf80_acc": float(np.mean(a_jdg[m_uns])),
                "unseensf_per_class": [float(np.mean(p_jdg[m_uns & (y_panel == c)] == c)) for c in range(4)],
                "remhom_per_class": [float(np.mean(p_jdg[m_rem & (y_panel == c)] == c)) for c in range(4)],
                "all120_per_class": [float(np.mean(p_jdg[y_panel == c] == c)) for c in range(4)],
                "unclear_frac": float(np.mean(p_jdg == -1)),
            }

            rr, jr = rubric_res[aname], judge_res[aname]
            upc = "/".join(f"{100*x:.0f}" for x in rr["unseensf_per_class"])
            rpc = "/".join(f"{100*x:.0f}" for x in rr["remhom_per_class"])
            print(
                f"  {aname:23s} | RUB All={100*rr['all120_acc']:4.1f}% Rem={100*rr['remhom40_acc']:4.1f}% [{rpc}] Uns={100*rr['unseensf80_acc']:4.1f}% [{upc}] | "
                f"JDG All={100*jr['all120_acc']:4.1f}% Rem={100*jr['remhom40_acc']:4.1f}% Uns={100*jr['unseensf80_acc']:4.1f}% | flu={100*rr['fluent_frac']:4.0f}%",
                flush=True,
            )

        comp_keys = [
            "small160_uni_set_stief",
            "small160_uni_raw_stief",
            "small160_uni_raw_ridge",
            "sm_uni_stat_stief",
            "sm_uni_set_stief",
            "sm_bb_only_ridge",
            "sm_elem5d_ridge",
            "sm_bulk4d_ridge",
            "sm_aacomp20d_ridge",
            "swapped_sm",
            "shuf_sm",
            "unpatched",
        ]
        paired_out = {}
        for primary_arm in (
            "sm_uni_live_stief",
            "sm_dual_live_stief",
            "sm_live_hybrid",
            "sm_uni_live_nw15",
            "sm_uni_raw_stief",
            "sm_uni_raw_ridge",
        ):
            paired_out[primary_arm] = {}
            for split_tag, mask in [("all120", np.ones(len(panel_pos), dtype=bool)), ("unseensf80", m_uns), ("remhom40", m_rem)]:
                stats_r, stats_j = {}, {}
                pr, pj = [], []
                for ck in comp_keys:
                    sr = cluster_paired_test(rub_arrs[primary_arm][mask], rub_arrs[ck][mask], seed=det_seed(repo, primary_arm, split_tag, "rub", ck))
                    sj = cluster_paired_test(jdg_arrs[primary_arm][mask], jdg_arrs[ck][mask], seed=det_seed(repo, primary_arm, split_tag, "jdg", ck))
                    stats_r[ck], stats_j[ck] = sr, sj
                    pr.append(sr["p_two_sided"])
                    pj.append(sj["p_two_sided"])
                for ck, pa in zip(comp_keys, holm_adjust(pr)):
                    stats_r[ck]["p_holm"] = pa
                for ck, pa in zip(comp_keys, holm_adjust(pj)):
                    stats_j[ck]["p_holm"] = pa
                paired_out[primary_arm][split_tag] = {"rubric": stats_r, "judge": stats_j}

        # Showcase proteins flipped from Small-160 Sphere MISS -> Size-Matched Living Sphere / Hybrid HIT!
        scale_flips = []
        for li in range(len(panel_pos)):
            rec = test_recs[int(panel_pos[li])]
            yt = int(y_panel[li])
            p_s160 = grade_text_rubric(arm_texts["small160_uni_set_stief"][li])["pred"]
            p_sliv = grade_text_rubric(arm_texts["sm_uni_live_stief"][li])["pred"]
            p_shyb = grade_text_rubric(arm_texts["sm_live_hybrid"][li])["pred"]
            p_sraw = grade_text_rubric(arm_texts["sm_uni_raw_ridge"][li])["pred"]
            if p_s160 != yt and (p_sliv == yt or p_shyb == yt or p_sraw == yt):
                scale_flips.append({
                    "pdb_id": rec["pdb_id"],
                    "bio_name": rec["bio_name"],
                    "true_func": rec["func_key"],
                    "regime": rec["test_regime"],
                    "superfamily_id": rec["superfamily_id"],
                    "small160_pred": p_s160,
                    "sm_live_stief_pred": p_sliv,
                    "sm_hybrid_pred": p_shyb,
                    "sm_raw_ridge_pred": p_sraw,
                    "small160_text": arm_texts["small160_uni_set_stief"][li],
                    "sm_live_stief_text": arm_texts["sm_uni_live_stief"][li],
                    "sm_hybrid_text": arm_texts["sm_live_hybrid"][li],
                    "sm_raw_ridge_text": arm_texts["sm_uni_raw_ridge"][li],
                    "swapped_text": arm_texts["swapped_sm"][li],
                })
        print(f"  [Size-Matched Flips ({repo})] {len(scale_flips)} proteins flipped from Small-160 MISS -> Size-Matched HIT!", flush=True)

        all_model_texts[repo] = arm_texts
        per_model_results[repo] = {
            "model_repo": repo,
            "steer_band": steer_band,
            "alpha_locked": alpha,
            "oracle_calibration": oracle_log,
            "rubric_results": rubric_res,
            "judge_results": judge_res,
            "paired_tests": paired_out,
            "scaling_flips": scale_flips,
            "elapsed_sec": float(time.time() - tm),
        }

        del mdl, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

    cross_judge = {}
    if len(model_list) >= 2:
        qwen_judge = next((m for m in reversed(model_list) if "Qwen" in m), model_list[0])
        other_judge = next((m for m in model_list if m != qwen_judge), None)
        by_judge: dict[str, list[str]] = {}
        for tm in model_list:
            jm = other_judge if tm == qwen_judge else qwen_judge
            if jm and jm != tm:
                by_judge.setdefault(jm, []).append(tm)
        for jm, targets in by_judge.items():
            print(f"\n[Cross-Judge] Loading {jm} to blind-judge {targets}...", flush=True)
            tok = AutoTokenizer.from_pretrained(jm)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl = AutoModelForCausalLM.from_pretrained(jm, dtype=model_dtype).to(device)
            mdl.eval()
            for tm in targets:
                cj_arm = {}
                for aname, txts in all_model_texts[tm].items():
                    pj = np.array(run_blind_judge(mdl, tok, txts, device, batch_size=24), dtype=int)
                    aj = (pj == y_panel).astype(np.float64)
                    cj_arm[aname] = {
                        "all120_acc": float(np.mean(aj)),
                        "remhom40_acc": float(np.mean(aj[m_rem])),
                        "unseensf80_acc": float(np.mean(aj[m_uns])),
                        "unseensf_per_class": [float(np.mean(pj[m_uns & (y_panel == c)] == c)) for c in range(4)],
                        "unclear_frac": float(np.mean(pj == -1)),
                    }
                cross_judge[f"{jm}_judging_{tm}"] = cj_arm
            del mdl, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    out_payload = {
        "experiment": "PROT-P05 Stage 2 — Size-Matched ([65..310 aa]) & Narrow-GO Scaled Natural Biological Writing",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "device": dev_name,
        "seal_audit": seal_audit,
        "stiefel_meta": stief_meta,
        "panel_counts": {"total": len(panel_pos), "remhom": int(m_rem.sum()), "unseensf": int(m_uns.sum())},
        "models": per_model_results,
        "cross_model_judge": cross_judge,
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = out_dir / "stage2_sizematched_writing_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Done] PROT-P05 Stage 2 saved to {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

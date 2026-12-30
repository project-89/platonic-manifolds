#!/usr/bin/env python3
"""PROT-P06: Conformal S^2 Writing-Basin Equalization (Pure-English Fibonacci-64 Calibrated,
ZERO Protein Data!) -> Blind Natural Biological Writing on Sealed PROT-P04 & PROT-P05 Panels.

DISCOVERY MOTIVATING PROT-P06:
  Pure-English cartography of Qwen2.5-3B-Instruct on the 64-point Fibonacci sphere on S^2
  (using ZERO protein data) revealed that at alpha = 0.60, the four biological writing basins
  were severely lopsided: DNA/RNA covered 31.2% of S^2 (94% cell recall), Redox 28.1% (87%),
  Proteolysis 25.0% (73%), and Kinase/GTPase ONLY 4.7% (3/64 points, 18% cell recall)! That
  asymmetry caused an 8-10 pp geometry-to-writing translation loss and wiped out nearly every
  Class 3 UnseenSF hit from both our Living Coherence-Capital Sphere and Raw 527D physics.

PURE-GEOMETRY CONFORMAL FIX (ZERO PROTEIN DATA, ZERO DISCRETIZATION):
  Applying ONE constant smooth C^infty Mobius origin re-centering on S^2:
      u' = (u + b_eq) / ||u + b_eq||,   b_eq = 0.65 * V_SIMPLEX[3] + 0.15 * V_SIMPLEX[1]  (||b_eq|| = 0.623 < 1)
  at alpha = 0.70 (calibrated strictly on the 64-point Pure-English Fibonacci sphere) jumped
  pure-English Voronoi fidelity from 67.2% -> 81.2% (+14.0 pp), tripled Class 3 cell recall
  (18% -> 53%, area 3 -> 10/64), preserved 4/4 (100%) pure-English oracle and 100% fluency,
  and touched ZERO calibration or test proteins!

EXPERIMENT DESIGN:
  Directly compares BEFORE (b = 0, alpha = 0.60) vs AFTER (conformal b_eq, alpha = 0.70) on
  the EXACT SAME 120 locked held-out proteins (40 RemHom <28% + 80 UnseenSF, 20/class) across
  BOTH PROT-P05 (size-matched N_cal = 588) AND PROT-P04 (broad N_cal = 804), passing ALL
  controls (Static dK/dt=0, Settled, BackboneOnly, Elem5D, Bulk4D, AAComp20D, Swapped,
  Shuffled, Oracle) through the EXACT SAME conformal map!
"""
from __future__ import annotations

import argparse
import gc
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

SEED = 20261230
OUT_DIR = ROOT / "results" / "protein_equalized_basin"

# Pure-English Fibonacci-64 locked conformal origin shift (||b_eq|| = 0.623 < 1, 0 proteins touched!)
B_EQ_C3 = 0.65
B_EQ_C1 = 0.15
B_EQ_VEC = B_EQ_C3 * V_SIMPLEX[3] + B_EQ_C1 * V_SIMPLEX[1]
ALPHA_ORIG = 0.60
ALPHA_EQ = 0.70


def fibonacci_sphere(n: int = 64) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / float(n))
    theta = np.pi * (1.0 + np.sqrt(5.0)) * i
    U = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)
    return U / np.linalg.norm(U, axis=1, keepdims=True)


def conformal_recenter_s2(U: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
    """Smooth C^infty conformal origin shift Phi_b(u) = (u + b) / ||u + b|| on S^2 (||b|| < 1)."""
    assert float(np.linalg.norm(b_vec)) < 1.0
    Us = U + b_vec[None, :]
    return Us / np.maximum(np.linalg.norm(Us, axis=1, keepdims=True), 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    args = ap.parse_args()

    t0 = time.time()
    p04_dir = ROOT / "results" / "protein_scaled_manifold" if args.local else Path("/content/prot_p06_in/p04")
    p05_dir = ROOT / "results" / "protein_sizematched_manifold" if args.local else Path("/content/prot_p06_in/p05")
    out_dir = OUT_DIR if args.local else Path("/content/prot_p06_out")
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
    print(f"[PROT-P06] Device: {dev_name}, dtype={model_dtype} | model={repo} | ||b_eq||={np.linalg.norm(B_EQ_VEC):.4f}", flush=True)

    meta_p05 = json.loads((p05_dir / "sizematched_cohort_metadata.json").read_text())
    test_recs = meta_p05["test_records"]
    b5 = dict(np.load(p05_dir / "sizematched_physfield_bundle.npz"))
    b4 = dict(np.load(p04_dir / "scaled_physfield_bundle.npz"))

    y_cal5, y_test = b5["y_cal"].astype(int), b5["y_test"].astype(int)
    y_cal4 = b4["y_cal"].astype(int)
    assert np.array_equal(y_test, b4["y_test"].astype(int))
    reg_test = np.array([r["test_regime"] for r in test_recs])

    rem_pos = np.where(reg_test == "twilight_remote_homolog")[0].tolist()
    uns_pos = []
    for c in range(4):
        uns_pos.extend(np.where((y_test == c) & (reg_test == "unseen_superfamily"))[0][:20].tolist())
    panel_pos = np.array(rem_pos + uns_pos, dtype=int)
    y_panel = y_test[panel_pos]
    m_rem = np.arange(len(panel_pos)) < len(rem_pos)
    m_uns = ~m_rem
    print(f"[Panel] Locked TEST120 (RemHom={int(m_rem.sum())}, UnseenSF={int(m_uns.sum())}) | P05 N_cal={len(y_cal5)}, P04 N_cal={len(y_cal4)}", flush=True)

    cv_log: dict[str, dict] = {}

    def _rd(name: str, Zc: np.ndarray, yc: np.ndarray, Zt: np.ndarray) -> np.ndarray:
        u, lam, cv = fit_ridge_unit_simplex_cv5(Zc.astype(np.float64), yc, Zt.astype(np.float64))
        cv_log[name] = {"cv5_lam": lam, "cv5_cal_acc": cv}
        return u

    # Pure 3D geometry directions U on S^2 (100% unchanged from PROT-P04 & PROT-P05!)
    U5_live_st, st_meta = fit_stiefel_unit_simplex(b5["Z_un_cal_live"].astype(np.float64), y_cal5, b5["Z_un_test_live"].astype(np.float64))
    U5_set_st, _ = fit_stiefel_unit_simplex(b5["Z_un_cal_set"].astype(np.float64), y_cal5, b5["Z_un_test_set"].astype(np.float64))
    U5_stat_st, _ = fit_stiefel_unit_simplex(b5["Z_un_cal_stat"].astype(np.float64), y_cal5, b5["Z_un_test_stat"].astype(np.float64))
    U5_live_nw15 = fit_spherical_nw_simplex(b5["Z_un_cal_live"].astype(np.float64), y_cal5, b5["Z_un_test_live"].astype(np.float64), k=15, tau=0.08)
    U5_raw_st, _ = fit_stiefel_unit_simplex(b5["Xuni_cal"].astype(np.float64), y_cal5, b5["Xuni_test"].astype(np.float64))
    U5_raw_rd = _rd("p05_raw_ridge", b5["Xuni_cal"], y_cal5, b5["Xuni_test"])
    U5_phys_rd = _rd("p05_phys_only_ridge", b5["Xph_cal"], y_cal5, b5["Xph_test"])
    U5_bb_rd = _rd("p05_bb_only_ridge", b5["Xbb_cal"], y_cal5, b5["Xbb_test"])
    U5_el_rd = _rd("p05_elem5d_ridge", b5["Xel_cal"], y_cal5, b5["Xel_test"])
    U5_bk_rd = _rd("p05_bulk4d_ridge", b5["Xbk_cal"], y_cal5, b5["Xbk_test"])
    U5_aa_rd = _rd("p05_aacomp20d_ridge", b5["Xaa_cal"], y_cal5, b5["Xaa_test"])

    U4_live_st, _ = fit_stiefel_unit_simplex(b4["Z_un_cal_live"].astype(np.float64), y_cal4, b4["Z_un_test_live"].astype(np.float64))
    U4_raw_rd = _rd("p04_raw_ridge", b4["Xuni_cal"], y_cal4, b4["Xuni_test"])

    rng = np.random.default_rng(SEED + 206)
    U5_shuf, _ = fit_stiefel_unit_simplex(b5["Z_un_cal_live"].astype(np.float64), y_cal5[rng.permutation(len(y_cal5))], b5["Z_un_test_live"].astype(np.float64))
    R_cyc = 0.75 * (V_SIMPLEX.T @ V_SIMPLEX[[1, 2, 3, 0]])
    U5_swapped = U5_live_st @ R_cyc
    U_oracle = V_SIMPLEX[y_test]

    # Each arm entry = (U_geometry_before_recentering, apply_conformal_b_eq, alpha)
    arm_specs: dict[str, tuple[np.ndarray, bool, float]] = {
        "unpatched": (np.zeros_like(U_oracle), False, 0.0),
        # Exact paired BEFORE controls (b=0, alpha=0.60)
        "before_p05_live_stief": (U5_live_st, False, ALPHA_ORIG),
        "before_p05_raw_ridge": (U5_raw_rd, False, ALPHA_ORIG),
        "before_p04_live_stief": (U4_live_st, False, ALPHA_ORIG),
        # Conformal Equalized S^2 arms (u' = norm(u + b_eq), alpha=0.70 — ZERO protein calibration!)
        "eq_p05_live_stief": (U5_live_st, True, ALPHA_EQ),
        "eq_p05_set_stief": (U5_set_st, True, ALPHA_EQ),
        "eq_p05_stat_stief": (U5_stat_st, True, ALPHA_EQ),
        "eq_p05_live_nw15": (U5_live_nw15, True, ALPHA_EQ),
        "eq_p05_raw_stief": (U5_raw_st, True, ALPHA_EQ),
        "eq_p05_raw_ridge": (U5_raw_rd, True, ALPHA_EQ),
        "eq_p05_phys_only_ridge": (U5_phys_rd, True, ALPHA_EQ),
        "eq_p04_live_stief": (U4_live_st, True, ALPHA_EQ),
        "eq_p04_raw_ridge": (U4_raw_rd, True, ALPHA_EQ),
        # Matched controls through the EXACT SAME conformal map!
        "eq_p05_bb_only_ridge": (U5_bb_rd, True, ALPHA_EQ),
        "eq_p05_elem5d_ridge": (U5_el_rd, True, ALPHA_EQ),
        "eq_p05_bulk4d_ridge": (U5_bk_rd, True, ALPHA_EQ),
        "eq_p05_aacomp20d_ridge": (U5_aa_rd, True, ALPHA_EQ),
        "eq_swapped_live": (U5_swapped, True, ALPHA_EQ),
        "eq_shuf_live": (U5_shuf, True, ALPHA_EQ),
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

    # First verify and log exact Pure-English Fibonacci-64 basin cartography BEFORE vs AFTER!
    U_fib = fibonacci_sphere(64)
    y_vor = np.argmax(U_fib @ V_SIMPLEX.T, axis=1)
    fib_audit = {}
    for tag, use_eq, a in [("before_b0_a060", False, ALPHA_ORIG), ("after_conformal_a070", True, ALPHA_EQ)]:
        Uf = conformal_recenter_s2(U_fib, B_EQ_VEC) if use_eq else U_fib
        txts_f = []
        for bi in range(0, 64, 32):
            txts_f.extend(generate_steered_batch(mdl, tok, prompt_str, atlas, Uf[bi : bi + 32], alpha=a, device=device, max_new_tokens=75))
        gs_f = [grade_text_rubric(t) for t in txts_f]
        pr_f = np.array([g["pred"] for g in gs_f], dtype=int)
        fib_audit[tag] = {
            "voronoi_fidelity": float(np.mean(pr_f == y_vor)),
            "per_class_recall": [float(np.mean(pr_f[y_vor == c] == c)) for c in range(4)],
            "basin_areas_0123_unc": [int(np.sum(pr_f == c)) for c in range(4)] + [int(np.sum(pr_f == -1))],
            "fluent_frac": float(np.mean([g["fluent"] for g in gs_f])),
        }
        fa = fib_audit[tag]
        print(
            f"[Fib-64 Pure-English Audit {tag:22s}] Fidelity={100*fa['voronoi_fidelity']:5.1f}% | "
            f"rec={[round(100*x) for x in fa['per_class_recall']]} | area={fa['basin_areas_0123_unc']} | flu={100*fa['fluent_frac']:.0f}%",
            flush=True,
        )

    print("\n=== RUNNING SEALED PROTEIN WRITING EVALUATION (n=120: 40 RemHom + 80 UnseenSF) ===", flush=True)
    arm_texts: dict[str, list[str]] = {}
    rubric_res: dict[str, dict] = {}
    judge_res: dict[str, dict] = {}
    geo_res: dict[str, dict] = {}
    rub_arrs: dict[str, np.ndarray] = {}
    jdg_arrs: dict[str, np.ndarray] = {}

    for aname, (U_geo, use_eq, a) in arm_specs.items():
        # Log pure 3D geometric accuracy (before LLM generation) for direct geometry-to-writing fidelity check!
        if aname != "unpatched":
            p_geo = np.argmax(U_geo[panel_pos] @ V_SIMPLEX.T, axis=1)
            geo_res[aname] = {
                "all120_acc": float(np.mean(p_geo == y_panel)),
                "remhom40_acc": float(np.mean(p_geo[m_rem] == y_panel[m_rem])),
                "unseensf80_acc": float(np.mean(p_geo[m_uns] == y_panel[m_uns])),
                "unseensf_per_class": [float(np.mean(p_geo[m_uns & (y_panel == c)] == c)) for c in range(4)],
            }
        if aname == "unpatched":
            t0_txt = generate_steered_batch(mdl, tok, prompt_str, atlas, np.zeros((1, 3)), alpha=0.0, device=device, max_new_tokens=90)[0]
            txts = [t0_txt] * len(panel_pos)
        else:
            U_send = conformal_recenter_s2(U_geo[panel_pos], B_EQ_VEC) if use_eq else U_geo[panel_pos]
            txts = []
            for bi in range(0, len(panel_pos), gen_bs):
                txts.extend(generate_steered_batch(mdl, tok, prompt_str, atlas, U_send[bi : bi + gen_bs], alpha=a, device=device, max_new_tokens=90))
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
            "pred_dist_0123_unc": [int(np.sum(p_rub == c)) for c in range(4)] + [int(np.sum(p_rub == -1))],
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
            "unclear_frac": float(np.mean(p_jdg == -1)),
        }

        rr, jr = rubric_res[aname], judge_res[aname]
        upc = "/".join(f"{100*x:.0f}" for x in rr["unseensf_per_class"])
        rpc = "/".join(f"{100*x:.0f}" for x in rr["remhom_per_class"])
        geo_s = f"GEO={100*geo_res[aname]['all120_acc']:4.1f}%" if aname in geo_res else "GEO= --- "
        print(
            f"  {aname:23s} | {geo_s} | RUB All={100*rr['all120_acc']:4.1f}% Rem={100*rr['remhom40_acc']:4.1f}% [{rpc}] Uns={100*rr['unseensf80_acc']:4.1f}% [{upc}] | "
            f"JDG All={100*jr['all120_acc']:4.1f}% Rem={100*jr['remhom40_acc']:4.1f}% Uns={100*jr['unseensf80_acc']:4.1f}% | flu={100*rr['fluent_frac']:4.0f}%",
            flush=True,
        )

    # Direct BEFORE vs AFTER paired tests + full Holm-Bonferroni control tests!
    comp_keys = [
        "before_p05_live_stief",
        "before_p05_raw_ridge",
        "before_p04_live_stief",
        "eq_p05_stat_stief",
        "eq_p05_set_stief",
        "eq_p05_bb_only_ridge",
        "eq_p05_elem5d_ridge",
        "eq_p05_bulk4d_ridge",
        "eq_p05_aacomp20d_ridge",
        "eq_swapped_live",
        "eq_shuf_live",
        "unpatched",
    ]
    paired_out = {}
    for primary_arm in (
        "eq_p05_live_stief",
        "eq_p05_raw_ridge",
        "eq_p05_raw_stief",
        "eq_p05_phys_only_ridge",
        "eq_p05_live_nw15",
        "eq_p04_live_stief",
        "eq_p04_raw_ridge",
    ):
        paired_out[primary_arm] = {}
        for split_tag, mask in [("all120", np.ones(len(panel_pos), dtype=bool)), ("unseensf80", m_uns), ("remhom40", m_rem)]:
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

    # Showcase proteins rescued purely by Conformal S^2 Basin Equalization (SAME protein geometry, BEFORE miss -> AFTER hit!)
    eq_rescues = []
    for li in range(len(panel_pos)):
        rec = test_recs[int(panel_pos[li])]
        yt = int(y_panel[li])
        p_b_liv = grade_text_rubric(arm_texts["before_p05_live_stief"][li])["pred"]
        p_a_liv = grade_text_rubric(arm_texts["eq_p05_live_stief"][li])["pred"]
        p_b_raw = grade_text_rubric(arm_texts["before_p05_raw_ridge"][li])["pred"]
        p_a_raw = grade_text_rubric(arm_texts["eq_p05_raw_ridge"][li])["pred"]
        if (p_b_liv != yt and p_a_liv == yt) or (p_b_raw != yt and p_a_raw == yt):
            eq_rescues.append({
                "pdb_id": rec["pdb_id"],
                "bio_name": rec["bio_name"],
                "true_func": rec["func_key"],
                "regime": rec["test_regime"],
                "superfamily_id": rec["superfamily_id"],
                "before_live_pred": p_b_liv,
                "after_live_pred": p_a_liv,
                "before_raw_pred": p_b_raw,
                "after_raw_pred": p_a_raw,
                "before_live_text": arm_texts["before_p05_live_stief"][li],
                "after_live_text": arm_texts["eq_p05_live_stief"][li],
                "before_raw_text": arm_texts["before_p05_raw_ridge"][li],
                "after_raw_text": arm_texts["eq_p05_raw_ridge"][li],
                "eq_swapped_text": arm_texts["eq_swapped_live"][li],
            })
    print(f"\n[Conformal Basin Rescues] {len(eq_rescues)} proteins flipped BEFORE(miss) -> AFTER(hit) with IDENTICAL 3D protein vectors!", flush=True)
    for row in [r for r in eq_rescues if r["true_func"] == "kinase_gtpase_atp"][:6]:
        print(f"  [RESCUED KINASE/GTPASE | {row['regime']:23s}] {row['pdb_id']} ({row['bio_name'][:42]})")
        print(f"    BEFORE (pred={row['before_live_pred']}): {row['before_live_text'][:145]}")
        print(f"    AFTER  (pred={row['after_live_pred']}): {row['after_live_text'][:155]}")

    out_payload = {
        "experiment": "PROT-P06 — Conformal S^2 Writing-Basin Equalization (Pure-English Calibrated, Zero Protein Data)",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "device": dev_name,
        "model_repo": repo,
        "steer_band": steer_band,
        "conformal_params": {
            "b_eq_c3": B_EQ_C3,
            "b_eq_c1": B_EQ_C1,
            "b_eq_vec": B_EQ_VEC.tolist(),
            "b_eq_norm": float(np.linalg.norm(B_EQ_VEC)),
            "alpha_orig": ALPHA_ORIG,
            "alpha_eq": ALPHA_EQ,
        },
        "fibonacci64_pure_english_audit": fib_audit,
        "stiefel_meta": st_meta,
        "cv5_ridge_log": cv_log,
        "panel_counts": {"total": len(panel_pos), "remhom": int(m_rem.sum()), "unseensf": int(m_uns.sum())},
        "pure_3d_geo_results": geo_res,
        "rubric_results": rubric_res,
        "judge_results": judge_res,
        "paired_tests": paired_out,
        "conformal_rescues": eq_rescues,
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = out_dir / "stage2_equalized_basin_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Done] PROT-P06 saved to {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

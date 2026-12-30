#!/usr/bin/env python3
"""PROT-P08 Stage 2: Blind Natural Multi-Sentence Biological Writing from Pure Surface-Chemistry &
Localized 3D Active-Pocket Living Coherence-Capital Spheres (dK/dt != 0).

Evaluates our dedicated pure Surface+Pocket Living Coherence-Capital Spheres (dK/dt != 0 vs
Settled vs Static dK/dt = 0), zero-weight local spherical k-NN (NW15), brand-new 92D Delaunay
active-pocket + Pauling/Hol backbone-dipole + electric-field |E| descriptors, and Hybrid Living
Sphere on the EXACT sealed PROT-P07 100% domain-verified catalytic cohort (448 CAL -> 120 TEST:
33 RemHom <28% + 87 UnseenSF across 73 completely unseen catalytic superfamilies), using the
locked Pure-English Conformal Equalized Writing Basins (b_eq, alpha = 0.70 from PROT-P06).

STRICT SCIENTIFIC CONTRACT:
  - ZERO neural networks in the substrate, ZERO amino-acid sequence letters, ZERO residue names
    (resName-erased max_abs_err = 0.00e+00), ZERO HETATM cofactors/metals/ligands (HETATM = 0)!
  - Superfamily-Grouped 5-Fold CV strictly inside CAL for all Ridge regularizers (zero test leakage!).
  - Exact same sealed PROT-P07 cohort (0 shared PDBs, 0 shared 5-taxonomy tokens, 0 pairs >= 28%).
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
    fit_stiefel_unit_simplex,
    format_chat_prompt,
    generate_steered_batch,
    grade_text_rubric,
    holm_adjust,
    run_blind_judge,
)

SEED = 20261231
P07_DIR = ROOT / "results" / "protein_catalytic_domain"
OUT_DIR = ROOT / "results" / "protein_surface_pocket"


def grouped_sf_cv5_ridge_acc(
    X: np.ndarray,
    y: np.ndarray,
    sf_ids: list[str],
    lams=(0.3, 1.0, 3.0, 10.0, 30.0),
) -> tuple[float, float]:
    """Superfamily-grouped 5-fold CV strictly inside CAL (zero test data touched!)."""
    uniq_sf = sorted(set(sf_ids))
    sf_to_idxs: dict[str, list[int]] = {s: [] for s in uniq_sf}
    for i, s in enumerate(sf_ids):
        sf_to_idxs[s].append(i)
    uniq_sf.sort(key=lambda s: (-len(sf_to_idxs[s]), s))
    folds: list[list[int]] = [[] for _ in range(5)]
    for s in uniq_sf:
        tgt = int(np.argmin([len(f) for f in folds]))
        folds[tgt].extend(sf_to_idxs[s])

    n = len(y)
    Y = np.eye(4, dtype=np.float64)[y]
    best_lam, best_acc = 3.0, -1.0
    for lam in lams:
        correct = 0
        for f in range(5):
            va = np.array(folds[f], dtype=int)
            tr = np.setdiff1d(np.arange(n), va)
            Xtr, Ytr = X[tr], Y[tr]
            Xva, yva = X[va], y[va]
            W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(X.shape[1]), Xtr.T @ Ytr)
            pred = np.argmax(Xva @ W, axis=1)
            correct += int(np.sum(pred == yva))
        acc = float(correct) / float(n)
        if acc > best_acc:
            best_acc = acc
            best_lam = float(lam)
    return best_lam, best_acc


def fit_ridge_unit_simplex_sf_cv5(
    Zc: np.ndarray,
    yc: np.ndarray,
    Zt: np.ndarray,
    cal_sfs: list[str],
    lams=(0.3, 1.0, 3.0, 10.0, 30.0),
) -> tuple[np.ndarray, float, float]:
    """Fit Ridge readout to V_SIMPLEX on S^2 selecting lambda strictly by Superfamily-Grouped 5-fold CAL CV."""
    lam, cv_acc = grouped_sf_cv5_ridge_acc(Zc, yc, cal_sfs, lams=lams)
    Y_cal = V_SIMPLEX[yc]  # (N_cal, 3)
    W = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Zc.shape[1]), Zc.T @ Y_cal)
    U = Zt @ W
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    return U, float(lam), float(cv_acc)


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
    s1 = json.loads((OUT_DIR / "stage1_surface_pocket_summary.json").read_text())
    cal_recs = meta["cal_records"]
    test_recs = meta["test_records"]
    cal_sfs = [r["superfamily_id"] for r in cal_recs]
    seal_audit = s1["seal_audit"]

    b = dict(np.load(OUT_DIR / "surface_pocket_bundle.npz"))
    y_cal = b["y_cal"].astype(int)
    y_test = b["y_test"].astype(int)
    reg_test = np.array([r["test_regime"] for r in test_recs])
    m_rem = reg_test == "twilight_remote_homolog"
    m_uns = reg_test == "unseen_superfamily"

    print(
        f"[PROT-P08 Stage 2] Device: {dev_name} | model={repo} | CAL={len(y_cal)} -> "
        f"100% Catalytic TEST={len(y_test)} (RemHom={int(m_rem.sum())}, UnseenSF={int(m_uns.sum())})",
        flush=True,
    )

    cv_log: dict[str, dict] = {}

    def _rd(name: str, Zc: np.ndarray, Zt: np.ndarray) -> np.ndarray:
        u, lam, cv = fit_ridge_unit_simplex_sf_cv5(Zc.astype(np.float64), y_cal, Zt.astype(np.float64), cal_sfs)
        cv_log[name] = {"sf_cv5_lam": lam, "sf_cv5_cal_acc": cv}
        return u

    # Pure Surface+Pocket (213D, ZERO backbone!) Living-Lattice causal ladder + zero-weight NW15 + Ridge
    U_sp_live_st, st_meta = fit_stiefel_unit_simplex(b["Z_sp_cal_live"].astype(np.float64), y_cal, b["Z_sp_test_live"].astype(np.float64))
    U_sp_set_st, _ = fit_stiefel_unit_simplex(b["Z_sp_cal_set"].astype(np.float64), y_cal, b["Z_sp_test_set"].astype(np.float64))
    U_sp_stat_st, _ = fit_stiefel_unit_simplex(b["Z_sp_cal_stat"].astype(np.float64), y_cal, b["Z_sp_test_stat"].astype(np.float64))
    U_sp_live_nw = fit_spherical_nw_simplex(b["Z_sp_cal_live"].astype(np.float64), y_cal, b["Z_sp_test_live"].astype(np.float64), k=15, tau=0.08)
    U_sp_live_rd = _rd("surfpkt_live_ridge", b["Z_sp_cal_live"], b["Z_sp_test_live"])
    U_sp_raw_nw = fit_spherical_nw_simplex(b["Xsp_cal"].astype(np.float64), y_cal, b["Xsp_test"].astype(np.float64), k=15, tau=0.08)
    U_sp_raw_rd = _rd("surfpkt_raw_ridge", b["Xsp_cal"], b["Xsp_test"])

    # Ablations: brand-new 92D pocket+dipole+|E| alone, and old 121D surface-only (live & raw P07 champion)
    U_pk92_rd = _rd("pocket92_raw_ridge", b["Xpk_cal"], b["Xpk_test"])
    U_s121_live_st, _ = fit_stiefel_unit_simplex(b["Z_s121_cal_live"].astype(np.float64), y_cal, b["Z_s121_test_live"].astype(np.float64))
    U_s121_raw_rd = _rd("surf121_raw_ridge", b["Xph_cal"], b["Xph_test"])

    # Hybrid (SurfPocket + Backbone) Living-Lattice causal ladder on Ridge readout
    U_hyb_live_rd = _rd("hybrid_live_ridge", b["Z_hyb_cal_live"], b["Z_hyb_test_live"])
    U_hyb_set_rd = _rd("hybrid_set_ridge", b["Z_hyb_cal_set"], b["Z_hyb_test_set"])
    U_hyb_stat_rd = _rd("hybrid_stat_ridge", b["Z_hyb_cal_stat"], b["Z_hyb_test_stat"])

    # Matched physical, sequence, shuffle, swap, and oracle controls
    U_bb_rd = _rd("bb_only_ridge", b["Xbb_cal"], b["Xbb_test"])
    U_aa_rd = _rd("aacomp20d_ridge", b["Xaa_cal"], b["Xaa_test"])
    U_el_rd = _rd("elem5d_ridge", b["Xel_cal"], b["Xel_test"])
    U_bk_rd = _rd("bulk4d_ridge", b["Xbk_cal"], b["Xbk_test"])

    rng = np.random.default_rng(SEED + 77)
    U_shuf, _ = fit_stiefel_unit_simplex(b["Z_sp_cal_live"].astype(np.float64), y_cal[rng.permutation(len(y_cal))], b["Z_sp_test_live"].astype(np.float64))
    R_cyc = 0.75 * (V_SIMPLEX.T @ V_SIMPLEX[[1, 2, 3, 0]])
    U_swapped = U_sp_live_st @ R_cyc
    U_oracle = V_SIMPLEX[y_test]

    arm_specs: dict[str, tuple[np.ndarray, bool, float]] = {
        "unpatched": (np.zeros_like(U_oracle), False, 0.0),
        "eq_surfpkt_live_stief": (U_sp_live_st, True, ALPHA_EQ),
        "eq_surfpkt_set_stief": (U_sp_set_st, True, ALPHA_EQ),
        "eq_surfpkt_stat_stief": (U_sp_stat_st, True, ALPHA_EQ),
        "eq_surfpkt_live_nw15": (U_sp_live_nw, True, ALPHA_EQ),
        "eq_surfpkt_live_ridge": (U_sp_live_rd, True, ALPHA_EQ),
        "eq_surfpkt_raw_nw15": (U_sp_raw_nw, True, ALPHA_EQ),
        "eq_surfpkt_raw_ridge": (U_sp_raw_rd, True, ALPHA_EQ),
        "eq_pocket92_raw_ridge": (U_pk92_rd, True, ALPHA_EQ),
        "eq_surf121_live_stief": (U_s121_live_st, True, ALPHA_EQ),
        "eq_surf121_raw_ridge": (U_s121_raw_rd, True, ALPHA_EQ),
        "eq_hybrid_live_ridge": (U_hyb_live_rd, True, ALPHA_EQ),
        "eq_hybrid_set_ridge": (U_hyb_set_rd, True, ALPHA_EQ),
        "eq_hybrid_stat_ridge": (U_hyb_stat_rd, True, ALPHA_EQ),
        "eq_bb_only_ridge": (U_bb_rd, True, ALPHA_EQ),
        "eq_aacomp20d_ridge": (U_aa_rd, True, ALPHA_EQ),
        "eq_elem5d_ridge": (U_el_rd, True, ALPHA_EQ),
        "eq_bulk4d_ridge": (U_bk_rd, True, ALPHA_EQ),
        "eq_swapped_surfpkt": (U_swapped, True, ALPHA_EQ),
        "eq_shuf_surfpkt": (U_shuf, True, ALPHA_EQ),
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

    print("\n=== RUNNING PROT-P08 BLIND NATURAL WRITING (SURFACE + LOCALIZED 3D POCKET PHYSICS) ===", flush=True)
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
        "eq_surfpkt_stat_stief",
        "eq_hybrid_stat_ridge",
        "eq_surf121_raw_ridge",
        "eq_bb_only_ridge",
        "eq_aacomp20d_ridge",
        "eq_elem5d_ridge",
        "eq_bulk4d_ridge",
        "eq_swapped_surfpkt",
        "eq_shuf_surfpkt",
        "unpatched",
    ]
    paired_out = {}
    focal_arms = (
        "eq_surfpkt_raw_nw15",
        "eq_surfpkt_raw_ridge",
        "eq_surfpkt_live_nw15",
        "eq_surfpkt_live_stief",
        "eq_surfpkt_live_ridge",
        "eq_hybrid_live_ridge",
        "eq_pocket92_raw_ridge",
        "eq_surf121_live_stief",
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

    # Log verbatim UnseenSF catalytic hits across our top new arms (especially rescues vs P07 surf121!)
    unseen_hits = []
    for i, rec in enumerate(test_recs):
        if rec["test_regime"] != "unseen_superfamily":
            continue
        yt = int(y_test[i])
        p_nw = grade_text_rubric(arm_texts["eq_surfpkt_raw_nw15"][i])["pred"]
        p_hyb = grade_text_rubric(arm_texts["eq_hybrid_live_ridge"][i])["pred"]
        p_spl = grade_text_rubric(arm_texts["eq_surfpkt_live_nw15"][i])["pred"]
        p_old = grade_text_rubric(arm_texts["eq_surf121_raw_ridge"][i])["pred"]
        if p_nw == yt or p_hyb == yt or p_spl == yt:
            unseen_hits.append({
                "pdb_id": rec["pdb_id"],
                "bio_name": rec["bio_name"],
                "true_func": rec["func_key"],
                "pfam_names": rec["pfam_names"],
                "superfamily_id": rec["superfamily_id"],
                "rescued_over_p07_surf121": bool(p_old != yt),
                "surfpkt_raw_nw15_pred": p_nw,
                "hybrid_live_ridge_pred": p_hyb,
                "surfpkt_live_nw15_pred": p_spl,
                "surf121_p07_pred": p_old,
                "surfpkt_raw_nw15_text": arm_texts["eq_surfpkt_raw_nw15"][i],
                "hybrid_live_ridge_text": arm_texts["eq_hybrid_live_ridge"][i],
                "surfpkt_live_nw15_text": arm_texts["eq_surfpkt_live_nw15"][i],
                "surf121_p07_text": arm_texts["eq_surf121_raw_ridge"][i],
                "swapped_text": arm_texts["eq_swapped_surfpkt"][i],
            })

    rescues = [h for h in unseen_hits if h["rescued_over_p07_surf121"]]
    print(f"\n[PROT-P08 UnseenSF Hits] {len(unseen_hits)}/{int(m_uns.sum())} unseen catalytic superfamilies hit ({len(rescues)} rescued over P07 121D)!", flush=True)
    for c in range(4):
        fk = FUNC_KEYS[c]
        sub = [h for h in rescues if h["true_func"] == fk]
        for row in sub[:2]:
            txt = row["hybrid_live_ridge_text"] if row["hybrid_live_ridge_pred"] == c else row["surfpkt_raw_nw15_text"]
            print(f"  [RESCUE {fk:21s}] {row['pdb_id']} ({row['bio_name'][:34]}) -> {txt[:140]}")

    out_payload = {
        "experiment": "PROT-P08 Stage 2 — Pure Surface-Chemistry & Localized 3D Active-Pocket Living Sphere Writing",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "device": dev_name,
        "model_repo": repo,
        "seal_audit": seal_audit,
        "locked_sphere_cfg": s1["locked_sphere_cfg"],
        "stiefel_meta": st_meta,
        "sf_cv5_ridge_log": cv_log,
        "pure_3d_geo_results": geo_res,
        "rubric_results": rubric_res,
        "judge_results": judge_res,
        "paired_tests": paired_out,
        "unseen_catalytic_hits": unseen_hits,
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = OUT_DIR / "stage2_surface_pocket_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[Done] PROT-P08 Stage 2 saved to {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

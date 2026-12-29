#!/usr/bin/env python3
"""PROT-P01 Stage 2 Part 2 (Fast Exact-Parity): Blind Causal 3D Fold Steering on Frozen OLMo-2-7B & Qwen2.5-7B.

Fixes the batch=1 vs batch=20 BF16 parity comparison to exact batch-shape-matched parity (0.00e+00),
uses batch_size=40 (2x faster on MPS), evaluates BOTH alpha=1.0 (unit dose) AND alpha=3.0 (M2D-L22 primary dose)
to measure both prior_cal AND unadjusted raw_lp breakthrough, saves per-model JSON checkpoints, and runs
exploratory blind free-text generation on held-out unseen-superfamily proteins (ZERO name, ZERO PDB ID, ZERO sequence).
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_compositional_atlas.run_gpu import capture_tail_context
from experiments.molecular_2d_rigid_rotation.causal_rigid_steering import score_tail_fast_mps
from experiments.protein_fold_manifold.run_llm_bridge_and_steering import (
    CAUSAL_MODELS,
    EVAL_BLIND_USER,
    EVAL_TEMPLATE_2WAY_POLES,
    EVAL_TEMPLATES_4WAY,
    FREEGEN_USER,
    K_PRIMARY,
    LOCAL_MODELS,
    OUT_DIR,
    SEED,
    V_SIMPLEX,
    build_fold_simplex_atlas,
    depth_layer_map,
    det_seed,
    fit_ridge_simplex,
    fit_stiefel_simplex,
    format_qa_header,
    load_local_model,
    route_simplex_basis,
    summarize_fc_arm,
    tokenize_with_qa_header,
)
from zero_nn.procrustes import cluster_paired_test, fit_rigid_procrustes, holm_adjust

BATCH_SIZE = 80  # Exact divisor of 160 (2 tiles) and 80 (1 tile) — 4x fewer MPS launches!
ALPHAS = (1.0, 3.0)


def score_options_exact_parity(
    model,
    tokenizer,
    cut_layer: int,
    device,
    blind_user: str,
    options: list[str],
    atlas: dict,
    U_by_arm: dict[str, np.ndarray],
    alphas: tuple[float, ...] = ALPHAS,
    batch_size: int = BATCH_SIZE,
) -> dict[str, dict[str, np.ndarray]]:
    """Exact batch-shape-matched tail scorer returning {f'a{alpha}': {arm: scores}}."""
    hdr_ids = tokenizer.encode(format_qa_header(blind_user), add_special_tokens=True)
    n_hdr = len(hdr_ids)
    n_opt = len(options)
    opt_data = []

    for opt_txt in options:
        full_ids, h_len = tokenize_with_qa_header(tokenizer, blind_user, opt_txt)
        assert h_len == n_hdr
        cont_ids = full_ids[n_hdr:]
        # Exact batch-shape-matched full-forward reference (batch_size tiles!)
        inp_b = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
        with torch.no_grad():
            out_b = model(input_ids=inp_b, output_hidden_states=True, use_cache=False)
        h_neu_cont_np = out_b.hidden_states[cut_layer][0, n_hdr:, :].float().cpu().numpy().astype(np.float64)
        M_routed = route_simplex_basis(atlas, h_neu_cont_np)  # (T_cont, D, 3)

        logits_ref = out_b.logits[0, n_hdr - 1 : -1, :].float()
        logp_ref = torch.log_softmax(logits_ref, dim=-1)
        tgt = torch.tensor(cont_ids, dtype=torch.long, device=device)
        lp_ref_b = float(logp_ref[torch.arange(len(cont_ids), device=device), tgt].mean().item())
        del out_b

        tail_ctx = capture_tail_context(model, full_ids, cut_layer, batch_size, device)
        lp_tail_zero = float(score_tail_fast_mps(model, tail_ctx, n_hdr, cut_layer, None, batch_size, device)[0])
        opt_data.append({
            "tail_ctx": tail_ctx,
            "M_routed": M_routed,
            "lp_ref_b": lp_ref_b,
            "lp_tail_zero": lp_tail_zero,
        })

    max_parity = max(abs(od["lp_tail_zero"] - od["lp_ref_b"]) for od in opt_data)
    print(f"    [Exact Batch-{batch_size} Tail Parity] max |tail_zero - full_forward| = {max_parity:.2e}", flush=True)
    if max_parity > 1e-4:
        raise RuntimeError(f"Exact batch-matched tail parity violated: {max_parity}")

    results_by_alpha: dict[str, dict[str, np.ndarray]] = {}
    for alpha in alphas:
        atag = f"alpha_{alpha:.1f}"
        scores_by_arm: dict[str, np.ndarray] = {}
        for arm_name, U_mat in U_by_arm.items():
            n_test = U_mat.shape[0]
            sc = np.zeros((n_test, n_opt), dtype=np.float64)
            for oi, od in enumerate(opt_data):
                if arm_name == "unpatched":
                    sc[:, oi] = od["lp_tail_zero"]
                else:
                    delta_tbd = (alpha * np.einsum("nj,tdj->tnd", U_mat, od["M_routed"])).astype(np.float32)
                    sc[:, oi] = score_tail_fast_mps(
                        model, od["tail_ctx"], n_hdr, cut_layer, delta_tbd, batch_size, device
                    ).astype(np.float64)
            scores_by_arm[arm_name] = sc
        results_by_alpha[atag] = scores_by_arm
    return results_by_alpha


def run_exploratory_freegen_doses(
    model,
    tokenizer,
    cut_layer: int,
    device,
    atlas: dict,
    records: list[dict],
    test_idx: np.ndarray,
    U_live: np.ndarray,
    alpha: float = 3.0,
) -> list[dict]:
    """Exploratory blind free-generation check (6 all_alpha + 6 all_beta unseen proteins) at dose alpha."""
    hdr_ids = tokenizer.encode(format_qa_header(FREEGEN_USER), add_special_tokens=True)
    picks = []
    for cls in (0, 1):
        cls_pos = [ti for ti in range(len(test_idx)) if records[test_idx[ti]]["class_idx"] == cls][:6]
        picks.extend(cls_pos)

    # Use M_hdr (header fold-class simplex frame) + M_mean blended so both header transition and continuation steer!
    M_steer = 0.5 * atlas["M_hdr"] + 0.5 * atlas["M_arr"].mean(axis=0)

    def _gen_one(u_vec: np.ndarray | None) -> str:
        ids = list(hdr_ids)
        delta_t = None
        if u_vec is not None:
            d_np = alpha * (M_steer @ u_vec)
            delta_t = torch.from_numpy(d_np).to(device=device, dtype=next(model.parameters()).dtype)

        def _hook(_mod, _inp, out):
            if delta_t is None:
                return out
            if isinstance(out, tuple):
                h = out[0].clone()
                h[:, len(hdr_ids) - 1 :, :] += delta_t
                return (h,) + out[1:]
            h = out.clone()
            h[:, len(hdr_ids) - 1 :, :] += delta_t
            return h

        handle = model.model.layers[cut_layer - 1].register_forward_hook(_hook)
        try:
            for _ in range(24):
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    logits = model(input_ids=inp).logits[0, -1, :]
                nxt = int(torch.argmax(logits).item())
                ids.append(nxt)
                if nxt == tokenizer.eos_token_id:
                    break
        finally:
            handle.remove()
        return tokenizer.decode(ids[len(hdr_ids) :], skip_special_tokens=True).strip().replace("\n", " ")

    samples = [{"pdb_id": "UNPATCHED", "true_class": "none", "text": _gen_one(None)}]
    for ti in picks:
        r = records[test_idx[ti]]
        samples.append({
            "pdb_id": r["pdb_id"],
            "bio_name": r["bio_name"],
            "true_class": r["class_key"],
            "superfamily": r["superfamily_name"],
            "text": _gen_one(U_live[ti]),
        })
    return samples


def main() -> None:
    t0 = time.time()
    records = json.loads((OUT_DIR / "cohort_metadata.json").read_text())
    bundle = dict(np.load(OUT_DIR / "protein_sphere_bundle.npz"))

    cal_idx = bundle["cal_idx"]
    test_idx = bundle["test_idx"]
    y_all = bundle["y_all"]
    y_cal = y_all[cal_idx]
    y_test = y_all[test_idx]
    clean_mask = np.array([bool(r["clean_name"]) for r in records], dtype=bool)
    cal_clean = np.array([i for i in range(len(cal_idx)) if clean_mask[cal_idx[i]]], dtype=int)

    Z_cal_live = bundle["Z_cal_live"].astype(np.float64)
    Z_test_live = bundle["Z_test_live"].astype(np.float64)
    Z_cal_set = bundle["Z_cal_settled"].astype(np.float64)
    Z_test_set = bundle["Z_test_settled"].astype(np.float64)
    Z_cal_stat = bundle["Z_cal_static"].astype(np.float64)
    Z_test_stat = bundle["Z_test_static"].astype(np.float64)
    Xb_cal = bundle["Xb_cal_u"].astype(np.float64)
    Xb_test = bundle["Xb_test_u"].astype(np.float64)
    Xa_cal = bundle["Xa_cal_u"].astype(np.float64)
    Xa_test = bundle["Xa_test_u"].astype(np.float64)

    U_stief_live, stief_meta = fit_stiefel_simplex(Z_cal_live, y_cal, Z_test_live)
    U_stief_set, _ = fit_stiefel_simplex(Z_cal_set, y_cal, Z_test_set)
    U_stief_stat, _ = fit_stiefel_simplex(Z_cal_stat, y_cal, Z_test_stat)
    U_ridge_live = fit_ridge_simplex(Z_cal_live, y_cal, Z_test_live, lam=1.0)
    U_bulk, _ = fit_stiefel_simplex(Xb_cal, y_cal, Xb_test)
    U_aa, _ = fit_stiefel_simplex(Xa_cal, y_cal, Xa_test)

    rng = np.random.default_rng(SEED + 99)
    y_cal_shuf = y_cal[rng.permutation(len(y_cal))]
    U_shuf, _ = fit_stiefel_simplex(Z_cal_live, y_cal_shuf, Z_test_live)

    R_cyc = 0.75 * (V_SIMPLEX.T @ V_SIMPLEX[[1, 2, 3, 0]])
    U_swapped = U_stief_live @ R_cyc
    U_oracle = V_SIMPLEX[y_test]
    U_zero = np.zeros_like(U_oracle)

    out_part2: dict = {"stiefel_meta": stief_meta, "alphas": list(ALPHAS), "batch_size": BATCH_SIZE, "models": {}}

    for mk in CAUSAL_MODELS:
        tm = time.time()
        hid = dict(np.load(OUT_DIR / "hidden_cache" / f"{mk}_protein_views.npz"))
        mdl, tok, device = load_local_model(mk)
        cut_layer = depth_layer_map(LOCAL_MODELS[mk]["layers"])["L75"]
        print(f"\n[Part 2: {mk}] Building pure-English 4-class simplex atlas at L75 (layer {cut_layer})...", flush=True)
        atlas = build_fold_simplex_atlas(mdl, tok, cut_layer, device)
        print(f"  Atlas entries={atlas['n_entries']} | mean_rad={atlas['mean_rad']:.3f}", flush=True)

        # 100% ZERO-LABEL rigid Q* routed arm (ZeroNN(3D) -> LLM(BioName L75) -> English fold header frame!)
        H_bio_full = hid["bioname__L75"].astype(np.float64)
        ch_zl = fit_rigid_procrustes(Z_cal_live[cal_clean], H_bio_full[cal_idx][cal_clean], d_proj=K_PRIMARY)
        H_hat_cal = ch_zl.transform_source(Z_cal_live) @ ch_zl.Ph.T
        H_hat_test = ch_zl.transform_source(Z_test_live) @ ch_zl.Ph.T
        h_mu_hat = H_hat_cal.mean(axis=0, keepdims=True)
        U_zl_cal = (H_hat_cal - h_mu_hat) @ atlas["B_hdr_pinv"].T
        rms_zl = float(np.sqrt(np.mean(np.sum(U_zl_cal ** 2, axis=1))))
        U_zl_test = ((H_hat_test - h_mu_hat) @ atlas["B_hdr_pinv"].T) / max(rms_zl, 1e-12)
        nrms = np.linalg.norm(U_zl_test, axis=1, keepdims=True)
        U_zl_test = np.where(nrms > 2.0, U_zl_test * (2.0 / np.maximum(nrms, 1e-12)), U_zl_test)

        U_by_arm = {
            "unpatched": U_zero,
            "ridge_W_live": U_ridge_live,
            "rigid_stiefel_live": U_stief_live,
            "rigid_stiefel_settled": U_stief_set,
            "rigid_stiefel_static": U_stief_stat,
            "rigid_Q_zero_label": U_zl_test,
            "bulk4d_stiefel": U_bulk,
            "aacomp20d_stiefel": U_aa,
            "swapped_fold_live": U_swapped,
            "shuf_stiefel_live": U_shuf,
            "oracle_4": U_oracle,
        }

        m_out: dict = {"cut_layer": cut_layer, "atlas_entries": atlas["n_entries"], "by_alpha": {}}

        # Score T1, T2, and T3_poles across all ALPHAS in one clean pass per template
        print(f"  [{mk}] Scoring blind 4-way template T1 across alphas={ALPHAS}...", flush=True)
        sc_t1_all = score_options_exact_parity(mdl, tok, cut_layer, device, EVAL_BLIND_USER, EVAL_TEMPLATES_4WAY["T1"], atlas, U_by_arm)
        print(f"  [{mk}] Scoring blind 4-way template T2 across alphas={ALPHAS}...", flush=True)
        sc_t2_all = score_options_exact_parity(mdl, tok, cut_layer, device, EVAL_BLIND_USER, EVAL_TEMPLATES_4WAY["T2"], atlas, U_by_arm)

        m01 = (y_test == 0) | (y_test == 1)
        y_01 = y_test[m01]
        U_01 = {a: U_mat[m01] for a, U_mat in U_by_arm.items()}
        U_01["swapped_fold_live"] = -U_stief_live[m01]
        print(f"  [{mk}] Scoring blind 2-way pole template T3_poles across alphas={ALPHAS}...", flush=True)
        sc_t3_all = score_options_exact_parity(mdl, tok, cut_layer, device, EVAL_BLIND_USER, EVAL_TEMPLATE_2WAY_POLES["T3_poles"], atlas, U_01)

        c_ids = np.arange(len(y_test))
        for alpha in ALPHAS:
            atag = f"alpha_{alpha:.1f}"
            sc1, sc2, sc3 = sc_t1_all[atag], sc_t2_all[atag], sc_t3_all[atag]
            t1_res, t2_res, t3_res = {}, {}, {}
            pooled_cal_arrs, pooled_raw_arrs, t3_cal_arrs, t3_raw_arrs = {}, {}, {}, {}

            for arm_name in U_by_arm:
                s1 = summarize_fc_arm(sc1[arm_name], sc1["unpatched"], y_test, n_classes=4)
                s2 = summarize_fc_arm(sc2[arm_name], sc2["unpatched"], y_test, n_classes=4)
                s3 = summarize_fc_arm(sc3[arm_name], sc3["unpatched"], y_01, n_classes=2)
                t1_res[arm_name] = {k: v for k, v in s1.items() if not k.startswith("_")}
                t2_res[arm_name] = {k: v for k, v in s2.items() if not k.startswith("_")}
                t3_res[arm_name] = {k: v for k, v in s3.items() if not k.startswith("_")}
                pooled_cal_arrs[arm_name] = 0.5 * (s1["_cal_arr"] + s2["_cal_arr"])
                pooled_raw_arrs[arm_name] = 0.5 * (s1["_raw_arr"] + s2["_raw_arr"])
                t3_cal_arrs[arm_name] = s3["_cal_arr"]
                t3_raw_arrs[arm_name] = s3["_raw_arr"]

            comp_keys = ["shuf_stiefel_live", "bulk4d_stiefel", "aacomp20d_stiefel", "swapped_fold_live", "rigid_stiefel_static"]
            comp_cal, comp_raw = {}, {}
            p_cal_list, p_raw_list = [], []
            for ck in comp_keys:
                st_c = cluster_paired_test(pooled_cal_arrs["rigid_stiefel_live"], pooled_cal_arrs[ck], c_ids, seed=det_seed(mk, atag, "cal", ck))
                st_r = cluster_paired_test(pooled_raw_arrs["rigid_stiefel_live"], pooled_raw_arrs[ck], c_ids, seed=det_seed(mk, atag, "raw", ck))
                comp_cal[ck] = st_c
                comp_raw[ck] = st_r
                p_cal_list.append(st_c["p_two_sided"])
                p_raw_list.append(st_r["p_two_sided"])
            for ck, pa in zip(comp_keys, holm_adjust(p_cal_list)):
                comp_cal[ck]["p_holm"] = float(pa)
            for ck, pa in zip(comp_keys, holm_adjust(p_raw_list)):
                comp_raw[ck]["p_holm"] = float(pa)

            pooled_4 = {
                a: {
                    "pooled_prior_cal_acc": float(np.mean(pooled_cal_arrs[a])),
                    "pooled_raw_lp_acc": float(np.mean(pooled_raw_arrs[a])),
                }
                for a in U_by_arm
            }
            m_out["by_alpha"][atag] = {
                "templates_4way": {"T1": t1_res, "T2": t2_res},
                "pooled_4way": {"arms": pooled_4, "paired_cal_stiefel_live_vs": comp_cal, "paired_raw_stiefel_live_vs": comp_raw},
                "template_2way_poles": {
                    "arms": t3_res,
                    "paired_cal_live_vs_shuf": cluster_paired_test(t3_cal_arrs["rigid_stiefel_live"], t3_cal_arrs["shuf_stiefel_live"], np.arange(len(y_01)), seed=det_seed(mk, atag, "t3_sh")),
                    "paired_raw_live_vs_shuf": cluster_paired_test(t3_raw_arrs["rigid_stiefel_live"], t3_raw_arrs["shuf_stiefel_live"], np.arange(len(y_01)), seed=det_seed(mk, atag, "t3_shr")),
                    "paired_cal_live_vs_bulk": cluster_paired_test(t3_cal_arrs["rigid_stiefel_live"], t3_cal_arrs["bulk4d_stiefel"], np.arange(len(y_01)), seed=det_seed(mk, atag, "t3_bk")),
                    "paired_cal_live_vs_swap": cluster_paired_test(t3_cal_arrs["rigid_stiefel_live"], t3_cal_arrs["swapped_fold_live"], np.arange(len(y_01)), seed=det_seed(mk, atag, "t3_sw")),
                },
            }

            print(f"\n=== [{mk} | {atag}] BLIND CAUSAL 3D FOLD STEERING (NO NAME, NO PDB ID, NO SEQUENCE!) ===", flush=True)
            for arm_name in U_by_arm:
                p4 = pooled_4[arm_name]
                p2 = t3_res[arm_name]
                print(
                    f"  {arm_name:22s} | 4-way(25%): cal={100*p4['pooled_prior_cal_acc']:5.1f}% raw={100*p4['pooled_raw_lp_acc']:5.1f}% | "
                    f"2-way poles(50%): cal={100*p2['prior_cal_acc']:5.1f}% raw={100*p2['raw_lp_acc']:5.1f}%",
                    flush=True,
                )

        # Exploratory blind free-text generation at alpha=3.0 (6 all_alpha + 6 all_beta unseen proteins)
        print(f"\n  [{mk}] Running exploratory blind free-text generation at alpha=3.0 (12 unseen proteins)...", flush=True)
        fg3 = run_exploratory_freegen_doses(mdl, tok, cut_layer, device, atlas, records, test_idx, U_stief_live, alpha=3.0)
        m_out["exploratory_blind_freegen_alpha3"] = fg3
        for row in fg3:
            print(f"    [{row['true_class']:9s}] {row['pdb_id']}: {row['text'][:115]}", flush=True)

        m_out["elapsed_sec"] = float(time.time() - tm)
        out_part2["models"][mk] = m_out
        (OUT_DIR / f"stage2_part2_{mk}.json").write_text(json.dumps(m_out, indent=2))
        print(f"  [{mk}] Saved checkpoint in {time.time()-tm:.1f}s", flush=True)

        del mdl
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    out_part2["total_elapsed_sec"] = float(time.time() - t0)
    (OUT_DIR / "stage2_part2_causal_steering.json").write_text(json.dumps(out_part2, indent=2))
    print(f"\n[Done] Stage 2 Part 2 saved ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

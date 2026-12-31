"""Self-contained Commit-1a molecule-blind GPU screen for M3D-27 (joint3d01).

Evaluates ZERO real molecular structures, SMILES, or labels.
Executes strictly on pinned BF16 Qwen/Qwen2.5-7B-Instruct (cut 21) and
allenai/OLMo-2-1124-7B-Instruct (cut 24):
  1. Engine preflight parity (u=0 tail-vs-full parity, KV-cached vs uncached parity,
     BATCH_SIZE=60 tile homogeneity) + exact wall-clock timing benchmark for Commit-2 budgeting.
  2. Track A 4-axis strictly neutral single-axis calibration (pol, chem, ring3d, chiral3d),
     complete subspace geometry (rank-1, rank-3 local SVD, held-out local Gram eigenvalues,
     matched random reference), and synthetic 8-way joint FC across ALL 6 clause permutations
     x 2 zero-keyword lexical families (fam_a, fam_b) for unpatched, stack_add, stack_cr,
     stack_ortho, stack_cr_ortho + 3x3 synthetic swap implementation sanity check.
  3. Optional 27-center 3D vector-tare structured free-gen screen (honest QUALIFIED / UNAVAILABLE).
  4. Track B molecule-blind 2D simplex vector-tare screen comparing equilateral, affine barycentric,
     and displacement-norm-matched affine across [-2,+2]^2 + [-1.5,+1.5]^2 grids on
     `gen_term_direct` (primary) and `gen_spatial_open` (prespecified exploratory boundary).

Usage:
  python -B joint3d_screen.py --out /content/joint3d_screen_receipt.json
"""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import platform
import time
from typing import Dict, Tuple

import numpy as np

try:
    from .joint3d_engine import (
        JOINT_FC_ALPHA,
        OLMO2_LOCKED_EQ_TARE,
        Y3_UNIT,
        analyze_4axis_subspace_geometry,
        build_1d_chat_atlas_flex,
        build_2d_simplex_atlas,
        generate_2d_simplex_doses,
        precompute_joint8_cache,
        score_joint8_cached_tail,
        screen_2d_simplex_tare,
        screen_3d_vector_tare,
        summarize_joint8_scores,
    )
    from .joint3d_prompts import (
        JOINT_ALL_6_ORDERS,
        JOINT_AXES_3,
        JOINT_COMBOS_8,
        JOINT_PARAPHRASE_FAMILIES,
        build_joint3d_inventory,
        order_tag,
        verify_joint3d_prompts,
    )
    from .speak3d_oracle_screen import (
        BATCH_SIZE,
        INSTRUCT_MODELS,
        encode_continuation_checked,
        load_instruct_model,
        render_chat_prefix,
    )
except ImportError:
    from joint3d_engine import (
        JOINT_FC_ALPHA,
        OLMO2_LOCKED_EQ_TARE,
        Y3_UNIT,
        analyze_4axis_subspace_geometry,
        build_1d_chat_atlas_flex,
        build_2d_simplex_atlas,
        generate_2d_simplex_doses,
        precompute_joint8_cache,
        score_joint8_cached_tail,
        screen_2d_simplex_tare,
        screen_3d_vector_tare,
        summarize_joint8_scores,
    )
    from joint3d_prompts import (
        JOINT_ALL_6_ORDERS,
        JOINT_AXES_3,
        JOINT_COMBOS_8,
        JOINT_PARAPHRASE_FAMILIES,
        build_joint3d_inventory,
        order_tag,
        verify_joint3d_prompts,
    )
    from speak3d_oracle_screen import (
        BATCH_SIZE,
        INSTRUCT_MODELS,
        encode_continuation_checked,
        load_instruct_model,
        render_chat_prefix,
    )


def run_model_screen(mk: str, inv: Dict[str, object], device: str) -> Dict[str, object]:
    import torch

    spec = INSTRUCT_MODELS[mk]
    cut = int(spec["primary_cut"])
    sys_j = str(inv["joint_system_prompt"])
    sys_m2d = str(inv["m2d_system_prompt"])

    print(f"\n================ [M3D-27 Commit-1a Screen: {mk}] {spec['repo']} (cut={cut}) ================", flush=True)
    t_model0 = time.time()
    model, tok = load_instruct_model(spec, device)

    # ------------------------------------------------------------------
    # 1. Track A: 4-Axis Strictly Neutral Single-Axis Calibration
    # ------------------------------------------------------------------
    t_cal0 = time.time()
    atlases_4 = {}
    for ax_name in ("pol", "chem", "ring3d", "chiral3d"):
        acfg = inv["axes_4"][ax_name]
        atlases_4[ax_name] = build_1d_chat_atlas_flex(
            model, tok, sys_j,
            acfg["neutral_user"], acfg["neg_user"], acfg["pos_user"],
            acfg["generic_clauses"], cut, device,
        )
        print(
            f"  [{mk}] atlas {ax_name:8s}: n_post={atlases_4[ax_name]['n_post_valid']:3d} "
            f"mean_rad={atlases_4[ax_name]['mean_post_rad']:.3f} header_rad={atlases_4[ax_name]['header_rad']:.3f}",
            flush=True,
        )
    atlases_3 = {k: atlases_4[k] for k in JOINT_AXES_3}
    t_cal = time.time() - t_cal0

    # ------------------------------------------------------------------
    # 2. Track A: Synthetic 8-Way Joint FC across ALL 6 Orders x 2 Lexical Families
    #    + Exact u=0 Tail Parity + Timing Benchmark
    # ------------------------------------------------------------------
    u_corners = np.array(
        [[(1.0 if p else -1.0), (1.0 if c else -1.0), (1.0 if s else -1.0)] for p, c, s in JOINT_COMBOS_8],
        dtype=np.float32,
    )
    modes = ("unpatched", "stack_add", "stack_cr", "stack_ortho", "stack_cr_ortho")
    heldout_grams = []
    max_zero_parity = 0.0
    max_u0_self_parity = 0.0
    total_eig_floor_hits = 0

    synth_fc: Dict[str, object] = {"by_family": {}, "overall": {}}
    bench_60_s = None
    agg_mode_scores = {m: {k: [] for k in ("joint8", "pol", "chem", "ring3d")} for m in modes}
    agg_raw_joint8 = {m: [] for m in modes}
    swap_sanity = {ax: {k: [] for k in ("joint8", "pol", "chem", "ring3d")} for ax in JOINT_AXES_3}

    for fam_idx, fam_name in enumerate(JOINT_PARAPHRASE_FAMILIES):
        fam_rec: Dict[str, object] = {}
        for ord_idx, order in enumerate(JOINT_ALL_6_ORDERS):
            ot = order_tag(order)
            cache = precompute_joint8_cache(
                model, tok, sys_j, str(inv["joint_comp_user_prompt"]),
                fam_name, order, cut, atlases_3, device,
                check_zero_parity=(fam_idx == 0 and ord_idx == 0),
            )
            heldout_grams.append(cache["grams"])
            max_zero_parity = max(max_zero_parity, cache["max_zero_parity_err"])
            max_u0_self_parity = max(max_u0_self_parity, cache.get("max_u0_self_parity_err", 0.0))
            total_eig_floor_hits += int(cache["n_eig_floor_hits"])

            # Benchmark exact wall-clock time for ONE 60-row tile on the first template
            if bench_60_s is None:
                u_tile60 = np.tile(u_corners, (8, 1))[:BATCH_SIZE]
                if device == "cuda":
                    torch.cuda.synchronize()
                elif device == "mps":
                    torch.mps.synchronize()
                tb0 = time.time()
                _ = score_joint8_cached_tail(model, cache, cut, mode="stack_cr_ortho", u_mat=u_tile60, alpha=JOINT_FC_ALPHA, device=device)
                if device == "cuda":
                    torch.cuda.synchronize()
                elif device == "mps":
                    torch.mps.synchronize()
                bench_60_s = float(time.time() - tb0)

            ord_rec = {"n_eig_floor_hits": int(cache["n_eig_floor_hits"]), "modes": {}}
            for m in modes:
                sc = score_joint8_cached_tail(model, cache, cut, mode=m, u_mat=u_corners, alpha=JOINT_FC_ALPHA, device=device)
                sm = summarize_joint8_scores(sc["delta_lp"], JOINT_COMBOS_8)
                sm_raw = summarize_joint8_scores(sc["raw_lp"], JOINT_COMBOS_8)
                ord_rec["modes"][m] = {"delta_lp": sm, "raw_lp_joint8": sm_raw["joint8"]}
                for k in ("joint8", "pol", "chem", "ring3d"):
                    agg_mode_scores[m][k].append(sm[k])
                agg_raw_joint8[m].append(sm_raw["joint8"])

            # Synthetic 3x3 swap implementation check on stack_cr_ortho (fam_a, P_C_S & S_C_P; packed into 1 tile of 24 rows!)
            if fam_idx == 0 and ord_idx in (0, 5):
                u_sw_list = []
                for aidx in range(3):
                    u_sw = u_corners.copy()
                    u_sw[:, aidx] *= -1.0
                    u_sw_list.append(u_sw)
                sc_sw_all = score_joint8_cached_tail(
                    model, cache, cut, mode="stack_cr_ortho", u_mat=np.vstack(u_sw_list), alpha=JOINT_FC_ALPHA, device=device
                )
                for aidx, ax in enumerate(JOINT_AXES_3):
                    sm_sw = summarize_joint8_scores(sc_sw_all["delta_lp"][aidx * 8 : (aidx + 1) * 8], JOINT_COMBOS_8)
                    for k in ("joint8", "pol", "chem", "ring3d"):
                        swap_sanity[ax][k].append(sm_sw[k])

            fam_rec[ot] = ord_rec
            del cache
        synth_fc["by_family"][fam_name] = fam_rec

    for m in modes:
        synth_fc["overall"][m] = {
            "joint8": round(float(np.mean(agg_mode_scores[m]["joint8"])), 4),
            "pol": round(float(np.mean(agg_mode_scores[m]["pol"])), 4),
            "chem": round(float(np.mean(agg_mode_scores[m]["chem"])), 4),
            "ring3d": round(float(np.mean(agg_mode_scores[m]["ring3d"])), 4),
            "raw_lp_joint8": round(float(np.mean(agg_raw_joint8[m])), 4),
        }
        ov = synth_fc["overall"][m]
        print(
            f"  [{mk} synth 8-way {m:15s}] joint8={ov['joint8']*100:5.1f}% (raw={ov['raw_lp_joint8']*100:5.1f}%) | "
            f"pol={ov['pol']*100:5.1f}% chem={ov['chem']*100:5.1f}% ring3d={ov['ring3d']*100:5.1f}%",
            flush=True,
        )
    synth_fc["swap_implementation_check"] = {
        ax: {k: round(float(np.mean(v)), 4) for k, v in d.items()} for ax, d in swap_sanity.items()
    }
    synth_fc["total_eig_floor_hits"] = total_eig_floor_hits

    # Subspace geometry analysis (rank-1, rank-3 SVD, held-out local Gram, matched random reference)
    geom_4axis = analyze_4axis_subspace_geometry(atlases_4, heldout_grams)
    print(f"  [{mk}] Rank-1 pairwise angles: {geom_4axis['rank1_mean_angles']}", flush=True)
    print(f"  [{mk}] Held-out local Gram min_eig: {geom_4axis['heldout_local_gram']['gram_min_eig']}", flush=True)

    # ------------------------------------------------------------------
    # 3. Optional 3D Vector-Tare Structured Free-Gen Feasibility Screen
    # ------------------------------------------------------------------
    t_fg30 = time.time()
    fg3_screen = screen_3d_vector_tare(model, tok, sys_j, cut, atlases_3, device)
    t_fg3 = time.time() - t_fg30
    print(
        f"  [{mk}] Optional 3D vector-tare screen: status={fg3_screen['status']} "
        f"(best_085={fg3_screen['best_085_hits']}/8, n_qual={fg3_screen['n_qualified']}, {t_fg3:.1f}s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Track B: 2D Simplex Vector-Tare Screen (Equilateral vs Affine vs Norm-Matched Affine)
    # ------------------------------------------------------------------
    t_2d0 = time.time()
    atlas_2d = build_2d_simplex_atlas(
        model, tok, sys_m2d,
        str(inv["m2d_cal_neu"]), list(inv["m2d_cal_fam"]), list(inv["m2d_generic_clauses"]),
        cut, device,
    )
    print(f"  [{mk}] 2D simplex triangle geometry: {atlas_2d['triangle_geometry']}", flush=True)

    # Preflight KV-cached vs uncached parity check on gen_term_direct (6 synthetic doses, affine)
    p_str0, p_ids0 = render_chat_prefix(tok, sys_m2d, inv["m2d_fg_prompts"]["gen_term_direct"]["user"])
    l_ids0 = encode_continuation_checked(tok, p_str0, p_ids0, inv["m2d_fg_prompts"]["gen_term_direct"]["lead_in"], f"{mk}_pf2d")
    u_pf = np.vstack([Y3_UNIT, 0.75 * Y3_UNIT]).astype(np.float32)
    pf_c = generate_2d_simplex_doses(model, tok, p_ids0 + l_ids0, len(p_ids0), cut, atlas_2d, u_vecs=u_pf, map_mode="affine", device=device, use_cache=True)
    pf_u = generate_2d_simplex_doses(model, tok, p_ids0 + l_ids0, len(p_ids0), cut, atlas_2d, u_vecs=u_pf, map_mode="affine", device=device, use_cache=False)
    kv_parity_mm = int(sum(1 for a, b in zip(pf_c["token_ids"], pf_u["token_ids"]) if a != b))
    if kv_parity_mm != 0:
        raise RuntimeError(f"[{mk}] KV-cache vs uncached 2D parity mismatch: {kv_parity_mm}/6")

    track_b_screens: Dict[str, object] = {}
    for pid, pcfg in inv["m2d_fg_prompts"].items():
        p_str, p_ids = render_chat_prefix(tok, sys_m2d, pcfg["user"])
        l_ids = encode_continuation_checked(tok, p_str, p_ids, pcfg["lead_in"], f"{mk}_{pid}")
        full_ids = p_ids + l_ids
        ast = len(p_ids)
        # Run equilateral & affine on both prompts; add affine_norm_matched on primary gen_term_direct
        map_modes = ("equilateral", "affine", "affine_norm_matched") if pid == "gen_term_direct" else ("equilateral", "affine")
        p_rec = {"prefix_len": ast, "lead_in_len": len(l_ids), "maps": {}}
        for mm in map_modes:
            sc2d = screen_2d_simplex_tare(model, tok, full_ids, ast, cut, atlas_2d, mm, device)
            p_rec["maps"][mm] = sc2d
            sel = sc2d["selected_tare"]
            fb = sc2d["best_fallback_nonqualified"]
            print(
                f"  [{mk} {pid} {mm:19s}] box2={sc2d['grid_counts_box2']} | "
                f"QUAL={sc2d['qualified']} "
                f"tare={sel['t_vec'] if sel else (fb['t_vec'] if fb else None)} "
                f"hits={sel['total_hits'] if sel else (fb['total_hits'] if fb else 0)}/15 "
                f"(disp={sc2d['grid_mean_disp_norm']:.2f})",
                flush=True,
            )
        track_b_screens[pid] = p_rec

    # For OLMo-2 J2 replication, verify exact synthetic oracle at locked historical tare (0.5625, -0.1875)
    olmo_hist_check = None
    if mk == "olmo2":
        tv_h = np.array(OLMO2_LOCKED_EQ_TARE, dtype=np.float32)
        u_h = np.array([tv_h + 0.75 * Y3_UNIT[si] for si in range(3)], dtype=np.float32)
        r_h = generate_2d_simplex_doses(model, tok, p_ids0 + l_ids0, len(p_ids0), cut, atlas_2d, u_vecs=u_h, map_mode="equilateral", device=device)
        olmo_hist_check = {
            "t_vec": list(OLMO2_LOCKED_EQ_TARE),
            "alpha": 0.75,
            "texts": r_h["texts"],
            "token_ids": r_h["token_ids"],
        }
        print(f"  [olmo2] Locked historical tare (0.5625, -0.1875) synthetic check: {r_h['texts']}", flush=True)

    t_2d = time.time() - t_2d0
    t_tot = time.time() - t_model0

    del model, tok
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()

    return {
        "model_key": mk,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "cut": cut,
        "preflight": {
            "max_u0_self_parity_err": float(max_u0_self_parity),
            "max_zero_dose_tail_parity_err": float(max_zero_parity),
            "zero_parity_passed": bool(max_u0_self_parity < 1e-4 and max_zero_parity < 1e-3),
            "kv_cache_2d_parity_mismatch": kv_parity_mm,
            "kv_parity_passed": bool(kv_parity_mm == 0),
            "bench_joint8_tile60_s": round(float(bench_60_s), 4) if bench_60_s is not None else None,
        },
        "timings_s": {
            "cal_4axis": round(t_cal, 2),
            "fg3_screen": round(t_fg3, 2),
            "track_b_2d": round(t_2d, 2),
            "total": round(t_tot, 2),
        },
        "track_a_geometry": geom_4axis,
        "track_a_synthetic_8way_fc": synth_fc,
        "track_a_optional_3d_tare": fg3_screen,
        "track_b_2d_triangle_geometry": atlas_2d["triangle_geometry"],
        "track_b_2d_tare_screens": track_b_screens,
        "olmo2_historical_tare_check": olmo_hist_check,
    }


def _resolve_device(req: str) -> Tuple[str, str, float]:
    import torch

    if req == "auto":
        if torch.cuda.is_available():
            dev = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
    else:
        dev = req
    if dev == "cuda":
        return dev, torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    if dev == "mps":
        return dev, f"Apple Silicon MPS ({platform.machine()})", 0.0
    return dev, f"CPU ({platform.machine()})", 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="M3D-27 (joint3d01) Commit-1a Molecule-Blind GPU Screen")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "mps", "cpu"))
    args = ap.parse_args()

    prompt_check = verify_joint3d_prompts()
    inv = build_joint3d_inventory()
    device, gpu_name, vram_gb = _resolve_device(args.device)
    t0 = time.time()

    receipt: Dict[str, object] = {
        "study_id": "M3D-27",
        "run_id": "joint3d01",
        "stage": "commit_1a_molecule_blind_screen",
        "device": device,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "prompt_verification": prompt_check,
        "inventory_sha256": inv["inventory_sha256"],
        "models": {},
    }
    for mk in ("qwen", "olmo2"):
        receipt["models"][mk] = run_model_screen(mk, inv, device)

    receipt["total_elapsed_s"] = round(time.time() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(receipt, indent=2) + "\n"
    args.out.write_text(txt, encoding="utf-8")
    print(f"\n[DONE] M3D-27 Commit-1a Screen complete in {receipt['total_elapsed_s']:.1f}s -> {args.out}", flush=True)
    print(f"[SHA256] {sha256(txt.encode('utf-8')).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()

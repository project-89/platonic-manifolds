"""Self-contained Commit-2 locked molecular GPU evaluation driver for M3D-27 (joint3d01).

STRICTLY LABEL-FREE ON GPU:
  - Reads ONLY `doses_bundle.npz` (zero test ground truth labels inside!) and
    `joint3d_screen_receipt.json` (Commit-1a molecule-blind screen selections).
  - Verifies exact SHA-256 digests of inputs before running.
  - Uses ONE unified production engine (`joint3d_engine.py`) shared identically with Commit-1a:
      * Track A + Track C: Cached late-layer 8-way joint 2D+3D compositional FC across
        balanced primary + reverse clause orders on `fam_a` (all Track A surgical & Track C
        switching arms + 4 physical GPU reassignment checks + row-order reversal determinism)
        and `fam_b` (second zero-keyword paraphrase family).
      * Optional 3D vector-tare free generation ONLY if qualified in Commit-1a.
      * Track B: Production `BATCH_SIZE = 60` KV-cached greedy 2D simplex free generation on
        180 fresh unseen halogen-benzene isomer pairs (360 molecules), executing exact J2
        (OLMo-2 historical equilateral replication + affine comparison) and J3 (Qwen affine
        rescue vs equally screened equilateral + displacement-norm-matched affine diagnostic +
        literal partner exchange + calibration swap + row-order reversal determinism).

Usage:
  python -B joint3d_gpu.py --doses /content/doses_bundle.npz \
      --screen /content/joint3d_screen_receipt.json --out-dir /content/joint3d_raw
"""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import platform
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from .joint3d_engine import (
        JOINT_FC_ALPHA,
        OLMO2_LOCKED_EQ_TARE,
        TARE2D_ALPHA_PRIMARY,
        TARE3D_ALPHA_PRIMARY,
        build_1d_chat_atlas_flex,
        build_2d_simplex_atlas,
        generate_2d_simplex_doses,
        generate_3d_joint_fg,
        precompute_joint8_cache,
        score_joint8_cached_tail,
    )
    from .joint3d_prompts import (
        JOINT3D_FG_PROMPT,
        JOINT_ALL_6_ORDERS,
        JOINT_AXES_3,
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
        TARE2D_ALPHA_PRIMARY,
        TARE3D_ALPHA_PRIMARY,
        build_1d_chat_atlas_flex,
        build_2d_simplex_atlas,
        generate_2d_simplex_doses,
        generate_3d_joint_fg,
        precompute_joint8_cache,
        score_joint8_cached_tail,
    )
    from joint3d_prompts import (
        JOINT3D_FG_PROMPT,
        JOINT_ALL_6_ORDERS,
        JOINT_AXES_3,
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


def _file_sha(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _reverse_order_idx(ord_idx: int) -> int:
    rev_t = tuple(reversed(JOINT_ALL_6_ORDERS[ord_idx]))
    return JOINT_ALL_6_ORDERS.index(rev_t)


def _deterministic_within_order_pair_perm(prim_ord_idx: np.ndarray, seed_tag: str) -> np.ndarray:
    """Deterministic pair permutation WITHIN each balanced primary_order_idx stratum (yielding molecule-level perm).
    Preserves clause-order templates while shuffling all (P, C) cells uniformly, making physical GPU replay
    directly comparable to the within-order 9,999-permutation test."""
    n_pairs = len(prim_ord_idx)
    seed = int.from_bytes(sha256(seed_tag.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    p_perm = np.arange(n_pairs, dtype=np.int64)
    for oi in sorted(set(int(x) for x in prim_ord_idx)):
        idx_o = np.where(prim_ord_idx == oi)[0]
        if len(idx_o) > 1:
            p_perm[idx_o] = rng.permutation(idx_o)
    mol_perm = np.empty(2 * n_pairs, dtype=np.int64)
    for new_i, old_i in enumerate(p_perm):
        mol_perm[2 * new_i] = 2 * old_i
        mol_perm[2 * new_i + 1] = 2 * old_i + 1
    return mol_perm


def _eval_track_a_family(
    model,
    tok,
    sys_j: str,
    user_j: str,
    family: str,
    cut: int,
    atlases_3: Dict[str, Dict[str, object]],
    primary_order_idx: np.ndarray,
    arm_doses: Dict[str, np.ndarray],
    include_reverse_order: bool,
    device: str,
) -> Dict[str, object]:
    """Score all Track A / Track C arms using cached late-layer tail execution across assigned clause orders."""
    n_pairs = len(primary_order_idx)
    n_mols = 2 * n_pairs
    mol_prim_ord = np.repeat(primary_order_idx, 2)
    mol_rev_ord = np.array([_reverse_order_idx(int(o)) for o in mol_prim_ord], dtype=np.int32)

    out_delta_prim: Dict[str, np.ndarray] = {k: np.empty((n_mols, 8), dtype=np.float32) for k in arm_doses}
    out_raw_prim: Dict[str, np.ndarray] = {k: np.empty((n_mols, 8), dtype=np.float32) for k in arm_doses}
    out_delta_rev: Dict[str, np.ndarray] = (
        {k: np.empty((n_mols, 8), dtype=np.float32) for k in arm_doses} if include_reverse_order else {}
    )
    out_raw_rev: Dict[str, np.ndarray] = (
        {k: np.empty((n_mols, 8), dtype=np.float32) for k in arm_doses} if include_reverse_order else {}
    )
    unpatched_raw_prim = np.empty((n_mols, 8), dtype=np.float32)
    unpatched_raw_rev = np.empty((n_mols, 8), dtype=np.float32) if include_reverse_order else None

    eig_floor_hits = 0
    max_zero_err = 0.0
    rev_det_max_err = 0.0

    for ord_i, order in enumerate(JOINT_ALL_6_ORDERS):
        idx_p = np.where(mol_prim_ord == ord_i)[0]
        idx_r = np.where(mol_rev_ord == ord_i)[0] if include_reverse_order else np.zeros(0, dtype=np.int64)
        if len(idx_p) == 0 and len(idx_r) == 0:
            continue

        cache = precompute_joint8_cache(
            model, tok, sys_j, user_j, family, order, cut, atlases_3, device,
            check_zero_parity=(ord_i == 0),
        )
        eig_floor_hits += int(cache["n_eig_floor_hits"])
        max_zero_err = max(max_zero_err, float(cache["max_zero_parity_err"]))

        if len(idx_p) > 0:
            unpatched_raw_prim[idx_p] = cache["base_lps"][None, :].astype(np.float32)
        if include_reverse_order and len(idx_r) > 0:
            unpatched_raw_rev[idx_r] = cache["base_lps"][None, :].astype(np.float32)

        # Pack ALL arms contiguously into fixed-width BATCH_SIZE=60 tiles (zero padding waste, exact tile invariance!)
        arm_names = list(arm_doses.keys())
        np_len = len(idx_p)
        nr_len = len(idx_r) if include_reverse_order else 0
        u_chunks = []
        slices = []
        cur = 0
        for aname in arm_names:
            u_full = arm_doses[aname]
            if np_len > 0:
                u_chunks.append(u_full[idx_p])
            if nr_len > 0:
                u_chunks.append(u_full[idx_r])
            slices.append((aname, cur, cur + np_len, cur + np_len + nr_len))
            cur += np_len + nr_len

        if u_chunks:
            sc_all = score_joint8_cached_tail(
                model, cache, cut, mode="stack_cr_ortho", u_mat=np.vstack(u_chunks), alpha=JOINT_FC_ALPHA, device=device
            )
            for aname, s0, s1, s2 in slices:
                if np_len > 0:
                    out_delta_prim[aname][idx_p] = sc_all["delta_lp"][s0:s1].astype(np.float32)
                    out_raw_prim[aname][idx_p] = sc_all["raw_lp"][s0:s1].astype(np.float32)
                if nr_len > 0:
                    out_delta_rev[aname][idx_r] = sc_all["delta_lp"][s1:s2].astype(np.float32)
                    out_raw_rev[aname][idx_r] = sc_all["raw_lp"][s1:s2].astype(np.float32)

        # Row-order reversal determinism check on `living_clr` for ord_i == 0
        if ord_i == 0 and "living_clr" in arm_doses and len(idx_p) > 0:
            u_rev_rows = arm_doses["living_clr"][idx_p][::-1].copy()
            sc_rev = score_joint8_cached_tail(
                model, cache, cut, mode="stack_cr_ortho", u_mat=u_rev_rows, alpha=JOINT_FC_ALPHA, device=device
            )
            diff_r = np.max(np.abs(sc_rev["delta_lp"][::-1] - out_delta_prim["living_clr"][idx_p]))
            rev_det_max_err = max(rev_det_max_err, float(diff_r))

        del cache

    return {
        "delta_prim": out_delta_prim,
        "raw_prim": out_raw_prim,
        "delta_rev": out_delta_rev,
        "raw_rev": out_raw_rev,
        "unpatched_raw_prim": unpatched_raw_prim,
        "unpatched_raw_rev": unpatched_raw_rev,
        "eig_floor_hits": eig_floor_hits,
        "max_zero_parity_err": max_zero_err,
        "row_reversal_max_err": rev_det_max_err,
    }


def _resolve_screen_tare(screen_map: dict) -> Tuple[Optional[np.ndarray], bool]:
    """Return `(t_vec, is_qualified)` from Commit-1a screen receipt (falling back to prespecified non-qualified best-hit comparator)."""
    if screen_map.get("qualified") and screen_map.get("selected_tare") is not None:
        return np.array(screen_map["selected_tare"]["t_vec"], dtype=np.float32), True
    fb = screen_map.get("best_fallback_nonqualified")
    if fb is not None:
        return np.array(fb["t_vec"], dtype=np.float32), False
    return None, False


def run_model_eval(
    mk: str,
    inv: Dict[str, object],
    doses: Dict[str, np.ndarray],
    screen_doc: Dict[str, object],
    out_dir: Path,
    device: str,
) -> Dict[str, object]:
    import torch

    spec = INSTRUCT_MODELS[mk]
    cut = int(spec["primary_cut"])
    sys_j = str(inv["joint_system_prompt"])
    sys_m2d = str(inv["m2d_system_prompt"])
    scr_m = screen_doc["models"][mk]

    print(f"\n================ [M3D-27 Commit-2 GPU Eval: {mk}] {spec['repo']} (cut={cut}) ================", flush=True)
    t0 = time.time()
    model, tok = load_instruct_model(spec, device)

    # 1. Rebuild identical 3-axis neutral atlases for Track A + Track C
    atlases_3 = {}
    for ax_name in JOINT_AXES_3:
        acfg = inv["axes_4"][ax_name]
        atlases_3[ax_name] = build_1d_chat_atlas_flex(
            model, tok, sys_j,
            acfg["neutral_user"], acfg["neg_user"], acfg["pos_user"],
            acfg["generic_clauses"], cut, device,
        )

    # 2. Assemble ALL Track A surgical & Track C switching arms (strictly label-free!)
    prim_ord_idx = doses["A_test__primary_order_idx"].astype(np.int32)
    n_pairs = len(prim_ord_idx)
    u_live = doses["A_dose_native__living_clr"].astype(np.float32)

    u_flip_p = u_live.copy(); u_flip_p[:, 0] *= -1.0
    u_flip_c = u_live.copy(); u_flip_c[:, 1] *= -1.0
    u_flip_s = u_live.copy(); u_flip_s[:, 2] *= -1.0

    fam_a_arms: Dict[str, np.ndarray] = {
        "living_clr": u_live,
        "flip_pol": u_flip_p,
        "flip_chem": u_flip_c,
        "flip_stereo": u_flip_s,
        # Track C switching-focused arms (Phase 1 polarity held common to living_clr per Astra Sec. 5.5 J4c)
        "prev_env_frozen_p1held": doses["A_dose_p1held__prev_env_frozen"].astype(np.float32),
        "static_uniform_p1held": doses["A_dose_p1held__static_uniform"].astype(np.float32),
        "kta_static_p1held": doses["A_dose_p1held__kta_static"].astype(np.float32),
        "shuffled_clr_p1held": doses["A_dose_p1held__shuffled_clr"].astype(np.float32),
        "direct_single_channel_p1held": doses["A_dose_p1held__direct_single_channel"].astype(np.float32),
        "restarted_clr_p1held": doses["A_dose_p1held__restarted_clr"].astype(np.float32),
        # Native full-arm vectors (including Phase 1 variation)
        "prev_env_frozen_native": doses["A_dose_native__prev_env_frozen"].astype(np.float32),
        "static_uniform_native": doses["A_dose_native__static_uniform"].astype(np.float32),
        "kta_static_native": doses["A_dose_native__kta_static"].astype(np.float32),
        "shuffled_clr_native": doses["A_dose_native__shuffled_clr"].astype(np.float32),
        "direct_single_channel_native": doses["A_dose_native__direct_single_channel"].astype(np.float32),
    }
    # 4 physical GPU molecule-reassignment replay checks within clause-order strata (Astra Sec. 6!)
    reassign_perms: Dict[str, List[int]] = {}
    for ri in range(4):
        perm = _deterministic_within_order_pair_perm(prim_ord_idx, f"M3D-27/joint3d01/gpu_reassign/{mk}/{ri}")
        fam_a_arms[f"reassign_{ri}"] = u_live[perm].copy()
        reassign_perms[f"reassign_{ri}"] = perm.tolist()

    t_ta0 = time.time()
    res_fam_a = _eval_track_a_family(
        model, tok, sys_j, str(inv["joint_comp_user_prompt"]),
        "fam_a", cut, atlases_3, prim_ord_idx, fam_a_arms,
        include_reverse_order=True, device=device,
    )
    print(
        f"  [{mk}] Track A fam_a (19 arms x prim+rev orders) done in {time.time()-t_ta0:.1f}s "
        f"(zero_err={res_fam_a['max_zero_parity_err']:.2e}, rev_det={res_fam_a['row_reversal_max_err']:.2e})",
        flush=True,
    )

    fam_b_arms: Dict[str, np.ndarray] = {
        "living_clr": u_live,
        "flip_pol": u_flip_p,
        "flip_chem": u_flip_c,
        "flip_stereo": u_flip_s,
        "prev_env_frozen_p1held": doses["A_dose_p1held__prev_env_frozen"].astype(np.float32),
        "static_uniform_p1held": doses["A_dose_p1held__static_uniform"].astype(np.float32),
        "kta_static_p1held": doses["A_dose_p1held__kta_static"].astype(np.float32),
        "shuffled_clr_p1held": doses["A_dose_p1held__shuffled_clr"].astype(np.float32),
        "direct_single_channel_p1held": doses["A_dose_p1held__direct_single_channel"].astype(np.float32),
    }
    t_tb0 = time.time()
    res_fam_b = _eval_track_a_family(
        model, tok, sys_j, str(inv["joint_comp_user_prompt"]),
        "fam_b", cut, atlases_3, prim_ord_idx, fam_b_arms,
        include_reverse_order=True, device=device,
    )
    print(f"  [{mk}] Track A fam_b (9 arms x prim+rev orders) done in {time.time()-t_tb0:.1f}s", flush=True)

    # Save Track A raw NPZ
    ta_arrays: Dict[str, np.ndarray] = {
        "fam_a__unpatched_raw_prim": res_fam_a["unpatched_raw_prim"],
        "fam_a__unpatched_raw_rev": res_fam_a["unpatched_raw_rev"],
        "fam_b__unpatched_raw_prim": res_fam_b["unpatched_raw_prim"],
        "fam_b__unpatched_raw_rev": res_fam_b["unpatched_raw_rev"],
    }
    for aname, arr in res_fam_a["delta_prim"].items():
        ta_arrays[f"fam_a__delta_prim__{aname}"] = arr
        ta_arrays[f"fam_a__raw_prim__{aname}"] = res_fam_a["raw_prim"][aname]
        ta_arrays[f"fam_a__delta_rev__{aname}"] = res_fam_a["delta_rev"][aname]
        ta_arrays[f"fam_a__raw_rev__{aname}"] = res_fam_a["raw_rev"][aname]
    for aname, arr in res_fam_b["delta_prim"].items():
        ta_arrays[f"fam_b__delta_prim__{aname}"] = arr
        ta_arrays[f"fam_b__raw_prim__{aname}"] = res_fam_b["raw_prim"][aname]
        ta_arrays[f"fam_b__delta_rev__{aname}"] = res_fam_b["delta_rev"][aname]
        ta_arrays[f"fam_b__raw_rev__{aname}"] = res_fam_b["raw_rev"][aname]

    ta_npz_path = out_dir / f"track_a_fc_{mk}.npz"
    np.savez_compressed(ta_npz_path, **ta_arrays)

    # 3. Optional 3D vector-tare free gen ONLY if qualified in Commit-1a
    fg3_eval: Dict[str, object] = {"status": scr_m["track_a_optional_3d_tare"]["status"]}
    if scr_m["track_a_optional_3d_tare"]["status"] == "QUALIFIED":
        t3_vec = np.array(scr_m["track_a_optional_3d_tare"]["selected_tare_3d"]["center"], dtype=np.float32)
        p_str3, p_ids3 = render_chat_prefix(tok, sys_j, JOINT3D_FG_PROMPT["user"])
        l_ids3 = encode_continuation_checked(tok, p_str3, p_ids3, JOINT3D_FG_PROMPT["lead_in"], f"{mk}_fg3_eval")
        u_fg3 = t3_vec[None, :] + TARE3D_ALPHA_PRIMARY * u_live
        r_fg3 = generate_3d_joint_fg(model, tok, p_ids3 + l_ids3, len(p_ids3), cut, atlases_3, u_mat=u_fg3, mode="stack_cr_ortho", device=device)
        fg3_eval.update({"center": t3_vec.tolist(), "texts": r_fg3["texts"], "token_ids": r_fg3["token_ids"]})

    # 4. Track B: 2D Simplex Vector-Tared Free Generation on 180 Fresh Unseen Pairs (360 mols)
    t_2d0 = time.time()
    atlas_2d = build_2d_simplex_atlas(
        model, tok, sys_m2d,
        str(inv["m2d_cal_neu"]), list(inv["m2d_cal_fam"]), list(inv["m2d_generic_clauses"]),
        cut, device,
    )
    pcfg = inv["m2d_fg_prompts"]["gen_term_direct"]
    p_str2, p_ids2 = render_chat_prefix(tok, sys_m2d, pcfg["user"])
    l_ids2 = encode_continuation_checked(tok, p_str2, p_ids2, pcfg["lead_in"], f"{mk}_b_direct")
    full_2d = p_ids2 + l_ids2
    ast_2d = len(p_ids2)

    u2_live = doses["B_test__u_live"].astype(np.float32)
    u2_partner = doses["B_test__u_partner_exchange"].astype(np.float32)
    u2_calswap = doses["B_test__u_cal_swap"].astype(np.float32)

    scr_2d = scr_m["track_b_2d_tare_screens"]["gen_term_direct"]["maps"]
    t_eq, q_eq = _resolve_screen_tare(scr_2d["equilateral"])
    t_aff, q_aff = _resolve_screen_tare(scr_2d["affine"])
    t_aff_nm, q_aff_nm = _resolve_screen_tare(scr_2d["affine_norm_matched"])

    def _run_2d(u_in: Optional[np.ndarray], mm: str) -> dict:
        r = generate_2d_simplex_doses(model, tok, full_2d, ast_2d, cut, atlas_2d, u_vecs=u_in, map_mode=mm, device=device)
        return {
            "map_mode": mm,
            "texts": r["texts"],
            "token_ids": r["token_ids"],
            "mean_disp_norm": round(float(r["mean_disp_norm"]), 4),
            "tile_mismatch_unpatched": int(r["tile_mismatch_unpatched"]),
        }

    b_arms: Dict[str, object] = {
        "unpatched": _run_2d(None, "equilateral"),
        "eq_untared_075": _run_2d(0.75 * u2_live, "equilateral"),
        "eq_untared_100": _run_2d(1.00 * u2_live, "equilateral"),
        "aff_untared_075": _run_2d(0.75 * u2_live, "affine"),
    }

    # OLMo-2 locked historical equilateral tare (0.5625, -0.1875) for J2 exact replication!
    if mk == "olmo2":
        tv_h = np.array(OLMO2_LOCKED_EQ_TARE, dtype=np.float32)[None, :]
        b_arms["eq_hist_tare_live"] = _run_2d(tv_h + TARE2D_ALPHA_PRIMARY * u2_live, "equilateral")
        b_arms["eq_hist_tare_partner_exch"] = _run_2d(tv_h + TARE2D_ALPHA_PRIMARY * u2_partner, "equilateral")
        b_arms["eq_hist_tare_cal_swap"] = _run_2d(tv_h + TARE2D_ALPHA_PRIMARY * u2_calswap, "equilateral")
        # 60-row tile homogeneity check for tare_only
        to_h = generate_2d_simplex_doses(
            model, tok, full_2d, ast_2d, cut, atlas_2d,
            u_vecs=np.repeat(tv_h, BATCH_SIZE, axis=0), map_mode="equilateral", device=device,
        )
        to_h_mm = int(sum(1 for t in to_h["token_ids"] if t != to_h["token_ids"][0]))
        b_arms["eq_hist_tare_only"] = {
            "t_vec": list(OLMO2_LOCKED_EQ_TARE),
            "tile_mismatch_60": to_h_mm,
            "text": to_h["texts"][0],
            "token_ids": to_h["token_ids"][0],
        }
        # Row-order reversal determinism check on primary J2 arm
        rev_h = _run_2d((tv_h + TARE2D_ALPHA_PRIMARY * u2_live)[::-1].copy(), "equilateral")
        rev_h_mm = int(sum(1 for a, b in zip(b_arms["eq_hist_tare_live"]["token_ids"], rev_h["token_ids"][::-1]) if a != b))
        b_arms["eq_hist_tare_live_rev_mismatch"] = rev_h_mm

    # Screen-selected (or disclosed best-hit fallback) equilateral comparator
    if t_eq is not None:
        tv_e = t_eq[None, :]
        b_arms["eq_screen_tare_meta"] = {"t_vec": t_eq.tolist(), "qualified": q_eq}
        b_arms["eq_screen_tare_live"] = _run_2d(tv_e + TARE2D_ALPHA_PRIMARY * u2_live, "equilateral")
        b_arms["eq_screen_tare_partner_exch"] = _run_2d(tv_e + TARE2D_ALPHA_PRIMARY * u2_partner, "equilateral")

    # Screen-selected affine arm (J3 primary for Qwen + cross-model comparison for OLMo-2)
    if t_aff is not None:
        tv_a = t_aff[None, :]
        b_arms["aff_screen_tare_meta"] = {"t_vec": t_aff.tolist(), "qualified": q_aff}
        b_arms["aff_screen_tare_live"] = _run_2d(tv_a + TARE2D_ALPHA_PRIMARY * u2_live, "affine")
        b_arms["aff_screen_tare_partner_exch"] = _run_2d(tv_a + TARE2D_ALPHA_PRIMARY * u2_partner, "affine")
        b_arms["aff_screen_tare_cal_swap"] = _run_2d(tv_a + TARE2D_ALPHA_PRIMARY * u2_calswap, "affine")
        to_a = generate_2d_simplex_doses(
            model, tok, full_2d, ast_2d, cut, atlas_2d,
            u_vecs=np.repeat(tv_a, BATCH_SIZE, axis=0), map_mode="affine", device=device,
        )
        to_a_mm = int(sum(1 for t in to_a["token_ids"] if t != to_a["token_ids"][0]))
        b_arms["aff_screen_tare_only"] = {
            "t_vec": t_aff.tolist(),
            "tile_mismatch_60": to_a_mm,
            "text": to_a["texts"][0],
            "token_ids": to_a["token_ids"][0],
        }
        rev_a = _run_2d((tv_a + TARE2D_ALPHA_PRIMARY * u2_live)[::-1].copy(), "affine")
        rev_a_mm = int(sum(1 for a, b in zip(b_arms["aff_screen_tare_live"]["token_ids"], rev_a["token_ids"][::-1]) if a != b))
        b_arms["aff_screen_tare_live_rev_mismatch"] = rev_a_mm

    # Same-history displacement-norm-matched affine diagnostic (Astra Sec. 4.1!)
    if t_aff_nm is not None:
        tv_nm = t_aff_nm[None, :]
        b_arms["aff_nm_screen_tare_meta"] = {"t_vec": t_aff_nm.tolist(), "qualified": q_aff_nm}
        b_arms["aff_nm_screen_tare_live"] = _run_2d(tv_nm + TARE2D_ALPHA_PRIMARY * u2_live, "affine_norm_matched")
        b_arms["aff_nm_screen_tare_partner_exch"] = _run_2d(tv_nm + TARE2D_ALPHA_PRIMARY * u2_partner, "affine_norm_matched")

    tb_json_path = out_dir / f"track_b_fg_{mk}.json"
    tb_json_path.write_text(json.dumps({"model_key": mk, "arms": b_arms}, indent=2) + "\n", encoding="utf-8")

    if fg3_eval["status"] == "QUALIFIED":
        fg3_path = out_dir / f"track_a_fg3_{mk}.json"
        fg3_path.write_text(json.dumps(fg3_eval, indent=2) + "\n", encoding="utf-8")
    else:
        fg3_path = None

    print(
        f"  [{mk}] Track B 2D free gen done in {time.time()-t_2d0:.1f}s | total model elapsed {time.time()-t0:.1f}s",
        flush=True,
    )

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
        "elapsed_s": round(time.time() - t0, 2),
        "track_a_npz": ta_npz_path.name,
        "track_a_npz_sha256": _file_sha(ta_npz_path),
        "track_b_json": tb_json_path.name,
        "track_b_json_sha256": _file_sha(tb_json_path),
        "track_a_fg3_json": fg3_path.name if fg3_path else None,
        "track_a_fg3_sha256": _file_sha(fg3_path) if fg3_path else None,
        "track_a_diagnostics": {
            "fam_a_eig_floor_hits": res_fam_a["eig_floor_hits"],
            "fam_a_max_zero_parity_err": res_fam_a["max_zero_parity_err"],
            "fam_a_row_reversal_max_err": res_fam_a["row_reversal_max_err"],
            "fam_b_eig_floor_hits": res_fam_b["eig_floor_hits"],
            "fam_b_max_zero_parity_err": res_fam_b["max_zero_parity_err"],
            "fam_b_row_reversal_max_err": res_fam_b["row_reversal_max_err"],
            "reassign_perms": reassign_perms,
        },
        "track_b_diagnostics": {
            "eq_hist_tare_live_rev_mismatch": b_arms.get("eq_hist_tare_live_rev_mismatch"),
            "aff_screen_tare_live_rev_mismatch": b_arms.get("aff_screen_tare_live_rev_mismatch"),
            "eq_screen_tare_meta": b_arms.get("eq_screen_tare_meta"),
            "aff_screen_tare_meta": b_arms.get("aff_screen_tare_meta"),
            "aff_nm_screen_tare_meta": b_arms.get("aff_nm_screen_tare_meta"),
        },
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
    ap = argparse.ArgumentParser(description="M3D-27 (joint3d01) Commit-2 Locked GPU Evaluation")
    ap.add_argument("--doses", type=Path, required=True)
    ap.add_argument("--screen", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "mps", "cpu"))
    args = ap.parse_args()

    verify_joint3d_prompts()
    inv = build_joint3d_inventory()
    screen_doc = json.loads(args.screen.read_text(encoding="utf-8"))
    doses_raw = np.load(args.doses)
    doses = {k: doses_raw[k] for k in doses_raw.files}

    # Guardrail: verify ZERO test ground-truth label keys exist inside doses_bundle.npz!
    forbidden = [k for k in doses if "__y_" in k or k.endswith("__y")]
    if forbidden:
        raise RuntimeError(f"LEAKAGE GUARD TRIGGERED: test label keys found in doses_bundle.npz: {forbidden}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device, gpu_name, vram_gb = _resolve_device(args.device)
    t0 = time.time()

    meta: Dict[str, object] = {
        "study_id": "M3D-27",
        "run_id": "joint3d01",
        "stage": "commit_2_locked_gpu_eval",
        "device": device,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "doses_bundle_sha256": _file_sha(args.doses),
        "screen_receipt_sha256": _file_sha(args.screen),
        "inventory_sha256": inv["inventory_sha256"],
        "models": {},
    }
    for mk in ("qwen", "olmo2"):
        meta["models"][mk] = run_model_eval(mk, inv, doses, screen_doc, args.out_dir, device)

    meta["total_elapsed_s"] = round(time.time() - t0, 2)
    meta_path = args.out_dir / "gpu_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] M3D-27 GPU Evaluation complete in {meta['total_elapsed_s']:.1f}s -> {args.out_dir}", flush=True)
    print(f"[SHA256 gpu_meta.json] {_file_sha(meta_path)}", flush=True)


if __name__ == "__main__":
    main()

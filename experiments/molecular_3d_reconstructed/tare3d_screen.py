"""Self-contained Commit-1a molecule-blind tare calibration & multi-depth T4 screen for M3D-26 (tare3d01).

Evaluates ZERO molecules — ONLY text-supervised, molecule-blind scalar calibration grids and
matched away-vs-toward forced-choice reversal screens across:
  1. Qwen/Qwen2.5-7B-Instruct (revision a09a35458c..., primary cut21, T4 depths cut14/18/21)
  2. allenai/OLMo-2-1124-7B-Instruct (revision 470b1fba1a..., primary cut24, T4 depths cut16/20/24)

Uses ONE unified production greedy cached decoder (`tare3d_engine.generate_production_doses`)
and ONE unified production FC scorer (`tare3d_engine.score_fc_block_u`) shared identically with
the Commit-2 molecular GPU evaluation (`tare3d_gpu.py`).

For every calibrated `(model, prompt, routing)` tuple:
  1. Primary uniform 129-point grid on [-2, +2] step 1/32, with 51 trailing batch-position
     duplicate-dose audit rows embedded into tile 3.
  2. Deterministic 129-point row-permutation repeat auditing batch-position stability.
  3. Candidate decoder transition center `t = (L + R) / 2` with guardrails `|t| <= 1.5`,
     `|L - R| <= 0.375`, clean flanks `[t - 0.50, t - 0.1875]` & `[t + 0.1875, t + 0.50]`,
     and zero contradictory polarity outside `[t - 0.1875, t + 0.1875]`.
  4. Independent validation of frozen `t` (NO recentering!) on the 128-point staggered half-grid
     plus fixed probes at `t ± 0.25` and `t ± 0.50`.
  5. Complete verbatim preservation of ALL passing AND failed calibration traces.

Usage (on Colab L4/G4 or local GPU):
  python -B tare3d_screen.py --out /content/tare_screen_receipt.json
"""
from __future__ import annotations

import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .speak3d_gpu import precompute_fc_specs_and_cache
    from .speak3d_oracle_screen import (
        BATCH_SIZE,
        INSTRUCT_MODELS,
        MAX_NEW_TOKENS,
        TAU_PRIMARY,
        build_1d_chat_atlas,
        encode_continuation_checked,
        load_instruct_model,
        render_chat_prefix,
    )
    from .speak3d_parser import parse_domain_output
    from .tare3d_engine import (
        T4_MARGIN_FLOOR,
        T4_MIN_BILATERAL_SLOTS,
        TARE_CLIP_U,
        TARE_GRID_U,
        TARE_STAGGER_GRID_U,
        TARE_VALID_PROBE_OFFSETS,
        analyze_tare_grid,
        generate_production_doses,
        get_duplicate_audit_source_indices,
        get_tare_permutation_indices,
        run_tare3d_preflight,
        score_fc_block_u,
        select_t4_depth,
        validate_tare_center,
    )
    from .tare3d_prompts import build_tare3d_inventory, verify_tare3d_prompt_inventory
except ImportError:
    from speak3d_gpu import precompute_fc_specs_and_cache
    from speak3d_oracle_screen import (
        BATCH_SIZE,
        INSTRUCT_MODELS,
        MAX_NEW_TOKENS,
        TAU_PRIMARY,
        build_1d_chat_atlas,
        encode_continuation_checked,
        load_instruct_model,
        render_chat_prefix,
    )
    from speak3d_parser import parse_domain_output
    from tare3d_engine import (
        T4_MARGIN_FLOOR,
        T4_MIN_BILATERAL_SLOTS,
        TARE_CLIP_U,
        TARE_GRID_U,
        TARE_STAGGER_GRID_U,
        TARE_VALID_PROBE_OFFSETS,
        analyze_tare_grid,
        generate_production_doses,
        get_duplicate_audit_source_indices,
        get_tare_permutation_indices,
        run_tare3d_preflight,
        score_fc_block_u,
        select_t4_depth,
        validate_tare_center,
    )
    from tare3d_prompts import build_tare3d_inventory, verify_tare3d_prompt_inventory


def _pack_trace(
    u_vals: Sequence[float],
    gen_res: Dict[str, object],
    domain: str,
    lead_in: str,
    require_geometric: bool,
) -> Tuple[List[str], List[dict]]:
    verdicts: List[str] = []
    rows: List[dict] = []
    texts = gen_res["texts"]
    tok_ids = gen_res["token_ids"]
    tok0_ids = gen_res["tok0_ids"]
    tok0_margins = gen_res["tok0_margins"]
    for i, u in enumerate(u_vals):
        pr = parse_domain_output(domain, lead_in, texts[i], require_geometric=require_geometric)
        verdicts.append(pr.label)
        rows.append({
            "u": float(u),
            "label": pr.label,
            "first_sentence_label": pr.first_sentence_label,
            "full_turn_label": pr.full_turn_label,
            "lexical_label": pr.lexical_label,
            "is_geometric": bool(pr.is_geometric),
            "full_turn_conflict": bool(pr.full_turn_conflict),
            "incomplete_truncation": bool(pr.incomplete_truncation),
            "tok0_id": int(tok0_ids[i]),
            "tok0_margin": float(tok0_margins[i]),
            "token_ids": list(tok_ids[i]),
            "text": texts[i],
        })
    return verdicts, rows


def calibrate_one_prompt(
    model,
    tok,
    *,
    model_key: str,
    layer: int,
    system_prompt: str,
    prompt_spec: Dict[str, str],
    domain: str,
    require_geometric: bool,
    routing: str,
    atlas: Dict[str, object],
    device: str,
) -> Dict[str, object]:
    """Run complete molecule-blind tare search + row-permutation audit + duplicate-position audit + staggered validation."""
    t0 = time.time()
    cid = prompt_spec["id"]
    p_str, p_ids = render_chat_prefix(tok, system_prompt, prompt_spec["user"])
    l_ids = encode_continuation_checked(tok, p_str, p_ids, prompt_spec["lead_in"], f"{cid}:lead")
    prompt_ids = p_ids + l_ids
    assist_start = len(p_ids)
    const_u = atlas["const_dir_unit"] if routing == "const_post_only" else None

    # 1. Unpatched baseline (true zero-intervention)
    unp = generate_production_doses(
        model, tok, prompt_ids, assist_start, layer, atlas,
        u_scalars=None, const_dir_unit=None, device=device,
    )
    unp_pr = parse_domain_output(domain, prompt_spec["lead_in"], unp["texts"][0], require_geometric=require_geometric)

    # 2. Primary 129-point uniform grid + 51 duplicate-position audit rows packed into tile 3
    dup_src_idx, n_pad = get_duplicate_audit_source_indices(len(TARE_GRID_U))
    dup_u = TARE_GRID_U[dup_src_idx]
    prim_padded = generate_production_doses(
        model, tok, prompt_ids, assist_start, layer, atlas,
        u_scalars=TARE_GRID_U, const_dir_unit=const_u, device=device,
        pad_values=dup_u, return_padded=True,
    )
    n_grid = len(TARE_GRID_U)
    prim_main = {
        "texts": prim_padded["texts"][:n_grid],
        "token_ids": prim_padded["token_ids"][:n_grid],
        "tok0_ids": prim_padded["tok0_ids"][:n_grid],
        "tok0_margins": prim_padded["tok0_margins"][:n_grid],
    }
    prim_verdicts, prim_rows = _pack_trace(TARE_GRID_U, prim_main, domain, prompt_spec["lead_in"], require_geometric)

    dup_texts = prim_padded["texts"][n_grid : n_grid + n_pad]
    dup_tok0_margins = prim_padded["tok0_margins"][n_grid : n_grid + n_pad]
    dup_verdicts = [
        parse_domain_output(domain, prompt_spec["lead_in"], txt, require_geometric=require_geometric).label
        for txt in dup_texts
    ]

    # 3. Full 129-point deterministic row-permutation repeat (same 129 values in shuffled batch positions)
    perm_idx = get_tare_permutation_indices(n_grid)
    u_perm = TARE_GRID_U[perm_idx]
    perm_res = generate_production_doses(
        model, tok, prompt_ids, assist_start, layer, atlas,
        u_scalars=u_perm, const_dir_unit=const_u, device=device,
    )
    inv_perm = np.argsort(perm_idx)
    perm_texts_aligned = [perm_res["texts"][int(i)] for i in inv_perm]
    perm_verdicts_aligned = [
        parse_domain_output(domain, prompt_spec["lead_in"], txt, require_geometric=require_geometric).label
        for txt in perm_texts_aligned
    ]

    prim_analysis = analyze_tare_grid(
        TARE_GRID_U,
        prim_verdicts,
        perm_verdicts=perm_verdicts_aligned,
        perm_texts=perm_texts_aligned,
        primary_texts=prim_main["texts"],
        dup_source_indices=dup_src_idx.tolist(),
        dup_verdicts=dup_verdicts,
        dup_texts=dup_texts,
        dup_tok0_margins=dup_tok0_margins,
        primary_tok0_margins=prim_main["tok0_margins"],
    )

    # 4. Staggered half-grid + fixed probe validation (run whenever candidate t is finite & within |t| <= 1.5!)
    val_block: Dict[str, object]
    t_cand = prim_analysis["t_candidate"]
    if t_cand is not None and abs(float(t_cand)) <= 1.5 + 1e-12:
        t_c = float(t_cand)
        probe_u = np.array([t_c + off for off in TARE_VALID_PROBE_OFFSETS], dtype=np.float64)
        val_u_all = np.concatenate([TARE_STAGGER_GRID_U, probe_u], axis=0)
        val_gen = generate_production_doses(
            model, tok, prompt_ids, assist_start, layer, atlas,
            u_scalars=val_u_all, const_dir_unit=const_u, device=device,
        )
        n_stag = len(TARE_STAGGER_GRID_U)
        val_verdicts_all, val_rows_all = _pack_trace(val_u_all, val_gen, domain, prompt_spec["lead_in"], require_geometric)
        stag_verdicts = val_verdicts_all[:n_stag]
        probe_verdicts = val_verdicts_all[n_stag:]
        val_summary = validate_tare_center(t_c, TARE_STAGGER_GRID_U, stag_verdicts, probe_u, probe_verdicts)
        val_block = {
            "evaluated": True,
            "summary": val_summary,
            "stagger_rows": val_rows_all[:n_stag],
            "probe_rows": val_rows_all[n_stag:],
            "gen_stats": val_gen["stats"],
        }
    else:
        val_block = {
            "evaluated": False,
            "summary": {
                "validation_passed": False,
                "failure_reasons": ["skipped_due_to_missing_or_out_of_bounds_candidate"],
                "t_frozen": None,
                "D_t": None,
            },
            "stagger_rows": [],
            "probe_rows": [],
            "gen_stats": None,
        }

    qualified = bool(prim_analysis["primary_passed"]) and bool(val_block["summary"]["validation_passed"])
    t_frozen = float(val_block["summary"]["t_frozen"]) if qualified else None
    D_t = float(val_block["summary"]["D_t"]) if qualified else None

    # 5. Also capture `tare_only` (single deterministic row at u = t_frozen) if qualified
    tare_only_rec: Optional[dict] = None
    if qualified and t_frozen is not None:
        to_gen = generate_production_doses(
            model, tok, prompt_ids, assist_start, layer, atlas,
            u_scalars=np.full(BATCH_SIZE, t_frozen, dtype=np.float64), const_dir_unit=const_u, device=device,
        )
        # Verify exact 60-row homogeneity at u = t_frozen!
        to_mm = int(sum(1 for tid in to_gen["token_ids"] if tid != to_gen["token_ids"][0]))
        to_pr = parse_domain_output(domain, prompt_spec["lead_in"], to_gen["texts"][0], require_geometric=require_geometric)
        tare_only_rec = {
            "u": t_frozen,
            "tile_mismatch_60": to_mm,
            "label": to_pr.label,
            "text": to_gen["texts"][0],
            "token_ids": to_gen["token_ids"][0],
            "tok0_margin": float(to_gen["tok0_margins"][0]),
        }

    elapsed = time.time() - t0
    status_str = f"QUALIFIED t={t_frozen:+.5f} D_t={D_t:.5f}" if qualified else f"UNAVAILABLE reasons={prim_analysis['failure_reasons'] + val_block['summary']['failure_reasons']}"
    print(
        f"  [{model_key}] {cid} ({routing}, geo={require_geometric}): {status_str} "
        f"[rev={prim_analysis['n_reversals']} perm_mm={prim_analysis['perm_audit'].get('n_verdict_mismatch')} "
        f"dup_mm={prim_analysis['dup_audit'].get('n_verdict_mismatch')} {elapsed:.1f}s]",
        flush=True,
    )

    return {
        "model_key": model_key,
        "layer": int(layer),
        "prompt_id": cid,
        "domain": domain,
        "require_geometric": bool(require_geometric),
        "routing": routing,
        "qualified": qualified,
        "status": "QUALIFIED" if qualified else "UNAVAILABLE",
        "t_frozen": t_frozen,
        "D_t": D_t,
        "elapsed_s": float(elapsed),
        "unpatched": {
            "label": unp_pr.label,
            "lexical_label": unp_pr.lexical_label,
            "text": unp["texts"][0],
            "token_ids": unp["token_ids"][0],
            "tok0_margin": float(unp["tok0_margins"][0]),
            "stats": unp["stats"],
        },
        "tare_only": tare_only_rec,
        "primary_analysis": prim_analysis,
        "primary_gen_stats": prim_padded["stats"],
        "perm_gen_stats": perm_res["stats"],
        "primary_rows": prim_rows,
        "validation": val_block,
    }


def evaluate_t4_literal_control(
    model,
    tok,
    *,
    system_prompt: str,
    chiral_cfg: Dict[str, object],
    layer: int,
    atlas_dummy: Dict[str, object],
    device: str,
) -> Dict[str, object]:
    """Unpatched literal textual R/S viewpoint-reversal positive control on the exact 6 locked T4 slots."""
    conts = {k: (v[0], v[1]) for k, v in chiral_cfg["rev_fc_locked"].items()}
    slot_order = list(conts.keys())

    def _score_unpatched(user_msg: str) -> Dict[str, float]:
        fc = precompute_fc_specs_and_cache(model, tok, system_prompt, user_msg, conts, layer, atlas_dummy, device)
        res = score_fc_block_u(model, fc, layer, u_scalars=None, const_dir_unit=None, device=device)
        out = {}
        for idx, sid in enumerate(slot_order):
            neg_lp = float(res["full_mean"][0, 2 * idx])
            pos_lp = float(res["full_mean"][0, 2 * idx + 1])
            out[sid] = pos_lp - neg_lp  # logP(CW) - logP(CCW)
        del fc
        return out

    m_away_S = _score_unpatched(chiral_cfg["view_away_lit_neg_user"])
    m_away_R = _score_unpatched(chiral_cfg["view_away_lit_pos_user"])
    m_toward_S = _score_unpatched(chiral_cfg["view_toward_lit_neg_user"])
    m_toward_R = _score_unpatched(chiral_cfg["view_toward_lit_pos_user"])

    per_slot = {}
    n_away_pos = 0
    n_toward_neg = 0
    n_bilateral = 0
    for sid in slot_order:
        d_away = float(m_away_R[sid] - m_away_S[sid])        # expected > 0 (R -> CW, S -> CCW)
        d_toward = float(m_toward_R[sid] - m_toward_S[sid])  # expected < 0 (R -> CCW, S -> CW)
        ok_a = d_away > T4_MARGIN_FLOOR
        ok_t = d_toward < -T4_MARGIN_FLOOR
        n_away_pos += int(ok_a)
        n_toward_neg += int(ok_t)
        n_bilateral += int(ok_a and ok_t)
        per_slot[sid] = {
            "m_away_S": m_away_S[sid],
            "m_away_R": m_away_R[sid],
            "delta_away_R_minus_S": d_away,
            "m_toward_S": m_toward_S[sid],
            "m_toward_R": m_toward_R[sid],
            "delta_toward_R_minus_S": d_toward,
            "away_passed": bool(ok_a),
            "toward_passed": bool(ok_t),
            "bilateral_passed": bool(ok_a and ok_t),
        }
    return {
        "n_slots": len(slot_order),
        "n_away_pass": int(n_away_pos),
        "n_toward_pass": int(n_toward_neg),
        "n_bilateral_pass": int(n_bilateral),
        "mean_delta_away": float(np.mean([per_slot[s]["delta_away_R_minus_S"] for s in slot_order])),
        "mean_delta_toward": float(np.mean([per_slot[s]["delta_toward_R_minus_S"] for s in slot_order])),
        "per_slot": per_slot,
    }


def evaluate_t4_depth_screen(
    model,
    tok,
    *,
    model_key: str,
    n_layers: int,
    cut: int,
    system_prompt: str,
    chiral_cfg: Dict[str, object],
    alpha: float,
    device: str,
) -> Dict[str, object]:
    """Build away-calibrated chiral atlas at `cut` and evaluate locked 6-slot bilateral reversal at u in (-α, 0, +α)."""
    atlas = build_1d_chat_atlas(
        model, tok, system_prompt,
        chiral_cfg["cal_neu_user"], chiral_cfg["cal_neg_user"], chiral_cfg["cal_pos_user"],
        chiral_cfg["generic_clauses"], cut, device,
    )
    conts = {k: (v[0], v[1]) for k, v in chiral_cfg["rev_fc_locked"].items()}
    slot_order = list(conts.keys())
    reps = BATCH_SIZE // 3
    u_batch = np.tile(np.array([-alpha, 0.0, alpha], dtype=np.float64), reps)

    def _eval_view(user_msg: str) -> Dict[str, Dict[str, float]]:
        fc = precompute_fc_specs_and_cache(model, tok, system_prompt, user_msg, conts, cut, atlas, device)
        res = score_fc_block_u(model, fc, cut, u_scalars=u_batch, const_dir_unit=None, device=device)
        out = {}
        for idx, sid in enumerate(slot_order):
            neg_fm = res["full_mean"][:, 2 * idx].reshape(reps, 3)
            pos_fm = res["full_mean"][:, 2 * idx + 1].reshape(reps, 3)
            m_full = pos_fm - neg_fm
            spread = float(np.max(np.abs(m_full - m_full[0:1])))
            if spread > 1e-5:
                raise RuntimeError(f"T4 FC tile spread {spread} on {model_key} cut={cut} {sid}")
            m0 = m_full[0]
            out[sid] = {
                "m_neg": float(m0[0]),
                "m_zero": float(m0[1]),
                "m_pos": float(m0[2]),
                "c_neg": float(m0[0] - m0[1]),
                "c_pos": float(m0[2] - m0[1]),
                "tile_spread": spread,
            }
        del fc
        return out

    away_res = _eval_view(chiral_cfg["view_away_user"])
    toward_res = _eval_view(chiral_cfg["view_toward_user"])
    per_slot = {}
    n_away_pass = 0
    n_toward_pass = 0
    n_bilateral = 0
    for sid in slot_order:
        a_s = away_res[sid]
        t_s = toward_res[sid]
        ok_a = (a_s["c_neg"] < -T4_MARGIN_FLOOR) and (a_s["c_pos"] > T4_MARGIN_FLOOR)
        ok_t = (t_s["c_neg"] > T4_MARGIN_FLOOR) and (t_s["c_pos"] < -T4_MARGIN_FLOOR)
        n_away_pass += int(ok_a)
        n_toward_pass += int(ok_t)
        n_bilateral += int(ok_a and ok_t)
        per_slot[sid] = {
            "away": a_s,
            "toward": t_s,
            "away_passed": bool(ok_a),
            "toward_passed": bool(ok_t),
            "bilateral_passed": bool(ok_a and ok_t),
        }

    depth_frac = float(cut / n_layers)
    print(
        f"  [{model_key}] T4 cut={cut}/{n_layers} ({100.0 * depth_frac:.2f}%): "
        f"away={n_away_pass}/6 toward={n_toward_pass}/6 bilateral={n_bilateral}/6 "
        f"(atlas n_post={atlas['n_post_valid']}, rad={atlas['mean_post_rad']:.3f})",
        flush=True,
    )
    return {
        "cut": int(cut),
        "n_layers": int(n_layers),
        "depth_frac": depth_frac,
        "alpha": float(alpha),
        "atlas_meta": {
            "n_raw": int(atlas["n_raw"]),
            "n_valid": int(atlas["n_valid"]),
            "n_post_valid": int(atlas["n_post_valid"]),
            "header_rad": float(atlas["header_rad"]),
            "mean_post_rad": float(atlas["mean_post_rad"]),
            "min_post_rad": float(atlas["min_post_rad"]),
        },
        "n_slots": len(slot_order),
        "n_away_pass": int(n_away_pass),
        "n_toward_pass": int(n_toward_pass),
        "n_bilateral_pass": int(n_bilateral),
        "per_slot": per_slot,
    }


def screen_one_model(model_key: str, inventory: Dict[str, object], device: str) -> Dict[str, object]:
    import torch

    t0 = time.time()
    spec = INSTRUCT_MODELS[model_key]
    primary_cut = int(spec["primary_cut"])
    n_layers = int(spec["layers"])
    sys_p = str(inventory["system_prompt"])
    ring_cfg = inventory["ring"]
    chiral_cfg = inventory["chiral"]

    print(f"\n================ [{model_key}] {spec['repo']} @ {spec['revision'][:10]} (primary cut={primary_cut}) ================", flush=True)
    model, tok = load_instruct_model(spec, device)

    # Build primary-depth ring & chiral 1D atlases
    ring_atlas = build_1d_chat_atlas(
        model, tok, sys_p,
        ring_cfg["cal_neu_user"], ring_cfg["cal_neg_user"], ring_cfg["cal_pos_user"],
        ring_cfg["generic_clauses"], primary_cut, device,
    )
    chiral_atlas = build_1d_chat_atlas(
        model, tok, sys_p,
        chiral_cfg["cal_neu_user"], chiral_cfg["cal_neg_user"], chiral_cfg["cal_pos_user"],
        chiral_cfg["generic_clauses"], primary_cut, device,
    )
    print(
        f"[{model_key}] Primary atlases ready: ring n_post={ring_atlas['n_post_valid']} (rad={ring_atlas['mean_post_rad']:.3f}), "
        f"chiral n_post={chiral_atlas['n_post_valid']} (rad={chiral_atlas['mean_post_rad']:.3f})",
        flush=True,
    )

    # Strict active fail-closed preflight using the exact locked ring open prompt & first T4 FC pair
    locked_ring_p = ring_cfg["locked_open"][model_key]
    fc_probe_cont = {"ch_rv1": tuple(chiral_cfg["rev_fc_locked"]["ch_rv1"])}
    preflight = run_tare3d_preflight(
        model, tok, sys_p,
        locked_ring_p["user"], locked_ring_p["lead_in"],
        chiral_cfg["view_away_user"], fc_probe_cont,
        primary_cut, ring_atlas, device,
    )
    print(f"[{model_key}] Preflight PASS: {preflight}", flush=True)

    # 1. Molecule-blind tare calibrations
    calibrations: Dict[str, dict] = {}

    def _run_cal(key: str, prompt_spec: Dict[str, str], domain: str, req_geo: bool, routing: str, atlas: dict):
        calibrations[key] = calibrate_one_prompt(
            model, tok,
            model_key=model_key,
            layer=primary_cut,
            system_prompt=sys_p,
            prompt_spec=prompt_spec,
            domain=domain,
            require_geometric=req_geo,
            routing=routing,
            atlas=atlas,
            device=device,
        )

    # T1 locked ring prompt: BOTH dyn_post_only AND const_post_only (for 2x3 routing-by-offset matrix!)
    _run_cal("t1_locked_ring_dyn", locked_ring_p, "ring", True, "dyn_post_only", ring_atlas)
    _run_cal("t1_locked_ring_const", locked_ring_p, "ring", True, "const_post_only", ring_atlas)

    # T2 4 brand-new ring open prompts (dyn_post_only)
    for p_spec in ring_cfg["t2_prompts"]:
        _run_cal(f"t2_{p_spec['id']}_dyn", p_spec, "ring", True, "dyn_post_only", ring_atlas)

    if model_key == "qwen":
        # Qwen locked chiral prompt: BOTH dyn_post_only AND const_post_only (for 2x3 routing-by-offset matrix!)
        _run_cal("locked_chiral_dyn", chiral_cfg["locked_open"], "chiral", True, "dyn_post_only", chiral_atlas)
        _run_cal("locked_chiral_const", chiral_cfg["locked_open"], "chiral", True, "const_post_only", chiral_atlas)
        # T3 4 brand-new chiral open prompts (Qwen primary)
        for p_spec in chiral_cfg["t3_prompts"]:
            _run_cal(f"t3_{p_spec['id']}_dyn", p_spec, "chiral", True, "dyn_post_only", chiral_atlas)
        # Secondary eligibility ledger: Qwen ring_direct_2
        _run_cal("sec_ring_direct_2_dyn", ring_cfg["secondary_direct"], "ring", False, "dyn_post_only", ring_atlas)
    else:
        # Secondary eligibility ledger: OLMo-2 chiral_open_3 & ring_direct_2
        _run_cal("sec_chiral_open_3_dyn", chiral_cfg["locked_open"], "chiral", True, "dyn_post_only", chiral_atlas)
        _run_cal("sec_ring_direct_2_dyn", ring_cfg["secondary_direct"], "ring", False, "dyn_post_only", ring_atlas)

    # 2. T4 Multi-depth viewpoint-reversal screen + literal textual R/S positive control
    print(f"[{model_key}] Evaluating T4 literal textual R/S positive control...", flush=True)
    t4_literal = evaluate_t4_literal_control(
        model, tok, system_prompt=sys_p, chiral_cfg=chiral_cfg,
        layer=primary_cut, atlas_dummy=chiral_atlas, device=device,
    )
    print(
        f"  [{model_key}] T4 literal R/S control: away={t4_literal['n_away_pass']}/6 "
        f"(mean Δ={t4_literal['mean_delta_away']:+.3f}), toward={t4_literal['n_toward_pass']}/6 "
        f"(mean Δ={t4_literal['mean_delta_toward']:+.3f}), bilateral={t4_literal['n_bilateral_pass']}/6",
        flush=True,
    )

    t4_depths = []
    for cut in inventory["t4_depth_grid"][model_key]:
        t4_depths.append(
            evaluate_t4_depth_screen(
                model, tok,
                model_key=model_key,
                n_layers=n_layers,
                cut=int(cut),
                system_prompt=sys_p,
                chiral_cfg=chiral_cfg,
                alpha=float(inventory["t4_locked_alpha"]),
                device=device,
            )
        )
    t4_selection = select_t4_depth(t4_depths, min_bilateral_slots=T4_MIN_BILATERAL_SLOTS)
    print(f"[{model_key}] T4 depth selection: {t4_selection}", flush=True)

    del model, tok
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    elapsed_total = time.time() - t0
    return {
        "model_key": model_key,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "layers": n_layers,
        "hidden": int(spec["hidden"]),
        "primary_cut": primary_cut,
        "elapsed_s": float(elapsed_total),
        "ring_atlas_meta": {
            "n_raw": int(ring_atlas["n_raw"]),
            "n_valid": int(ring_atlas["n_valid"]),
            "n_post_valid": int(ring_atlas["n_post_valid"]),
            "header_rad": float(ring_atlas["header_rad"]),
            "mean_post_rad": float(ring_atlas["mean_post_rad"]),
            "min_post_rad": float(ring_atlas["min_post_rad"]),
        },
        "chiral_atlas_meta": {
            "n_raw": int(chiral_atlas["n_raw"]),
            "n_valid": int(chiral_atlas["n_valid"]),
            "n_post_valid": int(chiral_atlas["n_post_valid"]),
            "header_rad": float(chiral_atlas["header_rad"]),
            "mean_post_rad": float(chiral_atlas["mean_post_rad"]),
            "min_post_rad": float(chiral_atlas["min_post_rad"]),
        },
        "preflight": preflight,
        "calibrations": calibrations,
        "t4_literal_control": t4_literal,
        "t4_depths": t4_depths,
        "t4_selection": t4_selection,
    }


def build_eligibility_summary(models_out: Dict[str, dict]) -> Dict[str, object]:
    """Build deterministic Commit-1b eligibility & frozen-tare summary directly from raw screen traces."""
    summary: Dict[str, object] = {}

    # T1 locked ring prompts & 2x3 routing-by-offset budgets
    t1_summary = {}
    for mk in ("qwen", "olmo2"):
        cals = models_out[mk]["calibrations"]
        cd = cals["t1_locked_ring_dyn"]
        cc = cals["t1_locked_ring_const"]
        both_q = bool(cd["qualified"]) and bool(cc["qualified"])
        D_common = (
            float(TARE_CLIP_U - max(abs(float(cd["t_frozen"])), abs(float(cc["t_frozen"]))))
            if both_q
            else None
        )
        t1_summary[mk] = {
            "prompt_id": cd["prompt_id"],
            "dyn_qualified": bool(cd["qualified"]),
            "t_dyn": cd["t_frozen"],
            "D_dyn": cd["D_t"],
            "const_qualified": bool(cc["qualified"]),
            "t_const": cc["t_frozen"],
            "D_const": cc["D_t"],
            "routing_matrix_both_qualified": both_q,
            "D_common_2x3": D_common,
        }
    summary["T1"] = {
        "eligible_recipients": [mk for mk in ("qwen", "olmo2") if t1_summary[mk]["dyn_qualified"]],
        "both_eligible": all(t1_summary[mk]["dyn_qualified"] for mk in ("qwen", "olmo2")),
        "by_model": t1_summary,
    }

    # T2: 4 locked new ring prompts (both recipients)
    t2_by_model = {}
    for mk in ("qwen", "olmo2"):
        cals = models_out[mk]["calibrations"]
        plist = []
        for i in range(4):
            c = cals[f"t2_ring_t2_{i}_dyn"]
            plist.append({
                "prompt_id": c["prompt_id"],
                "qualified": bool(c["qualified"]),
                "t_frozen": c["t_frozen"],
                "D_t": c["D_t"],
            })
        n_q = sum(int(x["qualified"]) for x in plist)
        t2_by_model[mk] = {"n_qualified": n_q, "eligible_3_of_4": n_q >= 3, "prompts": plist}
    summary["T2"] = {
        "eligible_recipients": [mk for mk in ("qwen", "olmo2") if t2_by_model[mk]["eligible_3_of_4"]],
        "both_eligible": all(t2_by_model[mk]["eligible_3_of_4"] for mk in ("qwen", "olmo2")),
        "by_model": t2_by_model,
    }

    # T3: 4 locked new chiral prompts (Qwen primary) + Qwen locked chiral 2x3 matrix
    q_cals = models_out["qwen"]["calibrations"]
    q_ch_d = q_cals["locked_chiral_dyn"]
    q_ch_c = q_cals["locked_chiral_const"]
    q_ch_both = bool(q_ch_d["qualified"]) and bool(q_ch_c["qualified"])
    t3_prompts = []
    for i in range(4):
        c = q_cals[f"t3_chiral_t3_{i}_dyn"]
        t3_prompts.append({
            "prompt_id": c["prompt_id"],
            "qualified": bool(c["qualified"]),
            "t_frozen": c["t_frozen"],
            "D_t": c["D_t"],
        })
    n_t3_q = sum(int(x["qualified"]) for x in t3_prompts)
    summary["T3"] = {
        "primary_recipient": "qwen",
        "n_qualified": n_t3_q,
        "eligible_3_of_4": n_t3_q >= 3,
        "prompts": t3_prompts,
        "locked_chiral_2x3": {
            "prompt_id": q_ch_d["prompt_id"],
            "dyn_qualified": bool(q_ch_d["qualified"]),
            "t_dyn": q_ch_d["t_frozen"],
            "D_dyn": q_ch_d["D_t"],
            "const_qualified": bool(q_ch_c["qualified"]),
            "t_const": q_ch_c["t_frozen"],
            "D_const": q_ch_c["D_t"],
            "routing_matrix_both_qualified": q_ch_both,
            "D_common_2x3": (
                float(TARE_CLIP_U - max(abs(float(q_ch_d["t_frozen"])), abs(float(q_ch_c["t_frozen"]))))
                if q_ch_both
                else None
            ),
        },
    }

    # T4: multi-depth viewpoint reversal
    t4_by_model = {mk: models_out[mk]["t4_selection"] for mk in ("qwen", "olmo2")}
    summary["T4"] = {
        "eligible_recipients": [mk for mk in ("qwen", "olmo2") if t4_by_model[mk]["qualified"]],
        "by_model": t4_by_model,
    }

    # Secondary eligibility ledger (strictly non-confirmatory unless pre-allocated!)
    summary["secondary_eligibility_ledger"] = {
        "qwen_ring_direct_2": {
            "qualified": bool(models_out["qwen"]["calibrations"]["sec_ring_direct_2_dyn"]["qualified"]),
            "t_frozen": models_out["qwen"]["calibrations"]["sec_ring_direct_2_dyn"]["t_frozen"],
            "D_t": models_out["qwen"]["calibrations"]["sec_ring_direct_2_dyn"]["D_t"],
        },
        "olmo2_chiral_open_3": {
            "qualified": bool(models_out["olmo2"]["calibrations"]["sec_chiral_open_3_dyn"]["qualified"]),
            "t_frozen": models_out["olmo2"]["calibrations"]["sec_chiral_open_3_dyn"]["t_frozen"],
            "D_t": models_out["olmo2"]["calibrations"]["sec_chiral_open_3_dyn"]["D_t"],
        },
        "olmo2_ring_direct_2": {
            "qualified": bool(models_out["olmo2"]["calibrations"]["sec_ring_direct_2_dyn"]["qualified"]),
            "t_frozen": models_out["olmo2"]["calibrations"]["sec_ring_direct_2_dyn"]["t_frozen"],
            "D_t": models_out["olmo2"]["calibrations"]["sec_ring_direct_2_dyn"]["D_t"],
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3D-26 (tare3d01) molecule-blind tare & multi-depth screen.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON receipt path")
    parser.add_argument("--models", nargs="+", default=["qwen", "olmo2"], choices=["qwen", "olmo2"])
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    inventory = build_tare3d_inventory()
    _ = verify_tare3d_prompt_inventory()

    t_start = time.time()
    models_out: Dict[str, dict] = {}
    for mk in args.models:
        models_out[mk] = screen_one_model(mk, inventory, device)

    receipt: Dict[str, object] = {
        "study": "M3D-26",
        "code": "tare3d01",
        "stage": "commit_1a_molecule_blind_tare_and_depth_screen",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "versions": {
            "torch": torch.__version__,
            "transformers": version("transformers"),
            "numpy": np.__version__,
        },
        "algorithm_constants": {
            "batch_size": BATCH_SIZE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "tau_primary": TAU_PRIMARY,
            "clip_u": TARE_CLIP_U,
            "grid_step": 1.0 / 32.0,
            "stagger_half_step": 1.0 / 64.0,
            "n_primary_grid": len(TARE_GRID_U),
            "n_stagger_grid": len(TARE_STAGGER_GRID_U),
            "t_abs_max": 1.5,
            "transition_width_max": 0.375,
            "flank_inner": 0.1875,
            "flank_outer": 0.50,
            "valid_probe_offsets": list(TARE_VALID_PROBE_OFFSETS),
            "t4_min_bilateral_slots": T4_MIN_BILATERAL_SLOTS,
            "t4_margin_floor": T4_MARGIN_FLOOR,
        },
        "inventory": inventory,
        "models": models_out,
        "eligibility_summary": build_eligibility_summary(models_out) if set(args.models) == {"qwen", "olmo2"} else None,
        "total_elapsed_s": float(time.time() - t_start),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Wrote tare screen receipt to {args.out} ({receipt['total_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

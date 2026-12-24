"""Self-contained Colab GPU evaluator for M3D-26 (tare3d01).

Evaluates frozen BF16 instruction-tuned dual-7B recipients sequentially using ONE unified
production greedy cached decoder (`tare3d_engine.generate_production_doses`) and ONE unified
production FC scorer (`tare3d_engine.score_fc_block_u`) shared bit-for-bit with the Commit-1a
molecule-blind tare calibration screen:
  1. Qwen/Qwen2.5-7B-Instruct (revision a09a35458c..., cut21; T4 depths cut14/18/21)
  2. allenai/OLMo-2-1124-7B-Instruct (revision 470b1fba1a..., cut24; T4 depths cut16/20/24)

Executes ALL Commit-1b locked evaluations from TARE3D_PROTOCOL.md:
  - T1 prospective rescue (hist_untared, amp_matched_untared, tared_live, tared_swap, 2x2
    amplitude-by-taring factorial, local_plane, mag_shuf, metric_ratio, blind_2d, unpatched,
    tare_only, reassign_0..3) + full 2x3 routing-by-offset matrix (D0, DD, DC, C0, CD, CC)
    + cliff-sensitivity sweeps (noise attenuation eps & tare perturbations t +/- 0.0625, 0.125)
  - T2 descriptive 4 new ring prompts (untared fallback + zero-screen generic_old_tare)
  - Locked Qwen chiral_open_3 full C_test_ind + C_test_mirror (100% mirror audit) + C_test_rep2
    (second-seed replication) + cliff-sensitivity sweeps
  - T3 descriptive 4 new chiral prompts (2 qualifying + 2 untared fallback + generic_old_tare
    + shuffled_prompt_tare + exact mirror audits on qualifying prompts)
  - T4 descriptive 3-depth viewpoint-reversal FC scoring on fresh C_test_ind
  - T5 continuous living CLR (dK/dt != 0) environment-switching speech arms (Phase 2 C -> C_test
    on Qwen chiral_open_3; Phase 3 A2 -> B_test on Qwen ring_open_1 & OLMo-2 ring_open_3)
  - Secondary OLMo-2 ring_direct_2 tared evaluation

Usage:
  python -B tare3d_gpu.py --doses /content/doses_bundle.npz --out-dir /content/tare3d_out
"""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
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
    from .tare3d_engine import (
        TARE_CLIP_U,
        compute_centered_doses,
        generate_production_doses,
        run_tare3d_preflight,
        score_fc_block_u,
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
    from tare3d_engine import (
        TARE_CLIP_U,
        compute_centered_doses,
        generate_production_doses,
        run_tare3d_preflight,
        score_fc_block_u,
    )
    from tare3d_prompts import build_tare3d_inventory, verify_tare3d_prompt_inventory

# Exact Commit-1b frozen screen parameters (verified against tare_screen_receipt.json SHA bbf7607886...)
SCREEN_RECEIPT_EXPECTED_SHA256 = "bbf760788633a3f13b0e86ecb323ba8532813234f744f26ce84812be40508ea8"

FROZEN_TARES: Dict[str, Dict[str, object]] = {
    "qwen": {
        "ring_open_1": {
            "alpha": 0.75,
            "t_dyn": -0.734375,
            "D_dyn": 1.265625,
            "t_const": -0.859375,
            "D_const": 1.140625,
            "D_common_2x3": 1.140625,
        },
        "chiral_open_3": {
            "alpha": 1.25,
            "t_dyn": -1.109375,
            "D_dyn": 0.890625,
            "t_const": None,  # failed |t| <= 1.5 guardrail at -1.515625
        },
        "t3_chiral": {
            "chiral_t3_0": {"qualified": True, "t_dyn": 0.65625, "D_dyn": 1.34375, "shuffled_t": 1.046875},
            "chiral_t3_1": {"qualified": False, "t_dyn": None, "D_dyn": None, "shuffled_t": 0.65625},
            "chiral_t3_2": {"qualified": False, "t_dyn": None, "D_dyn": None, "shuffled_t": 1.046875},
            "chiral_t3_3": {"qualified": True, "t_dyn": 1.046875, "D_dyn": 0.953125, "shuffled_t": 0.65625},
        },
    },
    "olmo2": {
        "ring_open_3": {
            "alpha": 1.00,
            "t_dyn": -0.890625,
            "D_dyn": 1.109375,
            "t_const": -0.4375,
            "D_const": 1.5625,
            "D_common_2x3": 1.109375,
        },
        "ring_direct_2": {
            "alpha": 0.75,
            "t_dyn": 0.390625,
            "D_dyn": 1.609375,
        },
    },
}

ATTENUATION_EPS_NONTRIVIAL = (0.01, 0.05, 0.10, 0.25)
TARE_PERTURB_NONZERO = (-0.125, -0.0625, 0.0625, 0.125)
T5_P3_ARMS = (
    "t5_p3_living_clr_cont",
    "t5_p3_prev_env_frozen",
    "t5_p3_static_uniform",
    "t5_p3_static_live_lam",
    "t5_p3_avail_static",
    "t5_p3_kta_static",
    "t5_p3_direct_single",
    "t5_p3_restarted_clr",
    "t5_p3_shadow_grad",
    "t5_p3_shuffled_cal",
)
T5_P2_ARMS = (
    "t5_p2_living_clr_cont",
    "t5_p2_prev_env_frozen",
    "t5_p2_static_uniform",
    "t5_p2_static_live_lam",
    "t5_p2_avail_static",
    "t5_p2_kta_static",
    "t5_p2_direct_single",
    "t5_p2_restarted_clr",
    "t5_p2_shadow_grad",
    "t5_p2_shuffled_cal",
)


def _file_sha(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _prep_prompt(tok, sys_p: str, prompt_spec: Dict[str, str]) -> Tuple[List[int], int]:
    p_str, p_ids = render_chat_prefix(tok, sys_p, prompt_spec["user"])
    l_ids = encode_continuation_checked(tok, p_str, p_ids, prompt_spec["lead_in"], prompt_spec["id"])
    return p_ids + l_ids, len(p_ids)


def _run_fg_arm(
    model,
    tok,
    prompt_ids: Sequence[int],
    assist_start: int,
    layer: int,
    atlas: Dict[str, object],
    *,
    u_scalars: Optional[np.ndarray],
    const_dir_unit: Optional[np.ndarray],
    device: str,
    meta: Dict[str, object],
) -> Dict[str, object]:
    res = generate_production_doses(
        model, tok, prompt_ids, assist_start, layer, atlas,
        u_scalars=u_scalars, const_dir_unit=const_dir_unit, device=device,
    )
    out = {
        "meta": dict(meta),
        "texts": res["texts"],
        "token_ids": res["token_ids"],
        "tok0_ids": res["tok0_ids"],
        "tok0_margins": res["tok0_margins"],
        "stats": res["stats"],
    }
    if u_scalars is not None:
        u64 = np.asarray(u_scalars, dtype=np.float64)
        out["u_summary"] = {
            "n": int(len(u64)),
            "min": float(np.min(u64)),
            "max": float(np.max(u64)),
            "mean": float(np.mean(u64)),
            "sha256_f64": sha256(u64.tobytes()).hexdigest(),
        }
    return out


def _run_tare_only(
    model,
    tok,
    prompt_ids: Sequence[int],
    assist_start: int,
    layer: int,
    atlas: Dict[str, object],
    *,
    t_val: float,
    const_dir_unit: Optional[np.ndarray],
    device: str,
    routing_name: str,
) -> Dict[str, object]:
    """Generate tare_only baseline once across 60 identical rows and assert 0 tile mismatch."""
    res = generate_production_doses(
        model, tok, prompt_ids, assist_start, layer, atlas,
        u_scalars=np.full(BATCH_SIZE, float(t_val), dtype=np.float64),
        const_dir_unit=const_dir_unit,
        device=device,
    )
    tile_mm = int(sum(1 for tid in res["token_ids"] if tid != res["token_ids"][0]))
    if tile_mm != 0:
        raise RuntimeError(f"tare_only tile mismatch ({tile_mm}/60) at t={t_val}, routing={routing_name}")
    return {
        "meta": {"kind": "tare_only", "t": float(t_val), "routing": routing_name},
        "texts": [res["texts"][0]],
        "token_ids": [res["token_ids"][0]],
        "tok0_ids": [res["tok0_ids"][0]],
        "tok0_margins": [res["tok0_margins"][0]],
        "tile_mismatch_60": tile_mm,
        "stats": res["stats"],
    }


def run_one_model(
    model_key: str,
    doses_npz: Dict[str, np.ndarray],
    inventory: Dict[str, object],
    out_dir: Path,
    device: str,
) -> Dict[str, object]:
    import torch

    t0 = time.time()
    spec = INSTRUCT_MODELS[model_key]
    primary_cut = int(spec["primary_cut"])
    n_layers = int(spec["layers"])
    sys_p = str(inventory["system_prompt"])
    ring_cfg = inventory["ring"]
    chiral_cfg = inventory["chiral"]
    frozen = FROZEN_TARES[model_key]

    print(f"\n================ [{model_key}] {spec['repo']} (cut={primary_cut}) ================", flush=True)
    model, tok = load_instruct_model(spec, device)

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
        f"[{model_key}] Atlases ready: ring n_post={ring_atlas['n_post_valid']} (rad={ring_atlas['mean_post_rad']:.3f}), "
        f"chiral n_post={chiral_atlas['n_post_valid']} (rad={chiral_atlas['mean_post_rad']:.3f})",
        flush=True,
    )

    locked_ring_p = ring_cfg["locked_open"][model_key]
    fc_probe_cont = {"ch_rv1": tuple(chiral_cfg["rev_fc_locked"]["ch_rv1"])}
    preflight = run_tare3d_preflight(
        model, tok, sys_p,
        locked_ring_p["user"], locked_ring_p["lead_in"],
        chiral_cfg["view_away_user"], fc_probe_cont,
        primary_cut, ring_atlas, device,
    )
    print(f"[{model_key}] Preflight PASS: {preflight}", flush=True)

    transcripts: Dict[str, object] = {}
    fc_arrays: Dict[str, np.ndarray] = {}

    # -----------------------------------------------------------------------
    # BLOCK 1: T1 Locked Ring Open + 2x3 Routing Matrix + 2x2 Factorial + Cliff + T5 Phase 3
    # -----------------------------------------------------------------------
    r_spec = frozen[locked_ring_p["id"]]
    alpha_r = float(r_spec["alpha"])
    t_r_dyn = float(r_spec["t_dyn"])
    D_r_dyn = float(r_spec["D_dyn"])
    t_r_const = float(r_spec["t_const"])
    D_r_com = float(r_spec["D_common_2x3"])
    p_ids_r, ast_r = _prep_prompt(tok, sys_p, locked_ring_p)
    const_r = ring_atlas["const_dir_unit"]

    print(f"[{model_key}] Block 1: T1 ({locked_ring_p['id']}, α={alpha_r}, t_dyn={t_r_dyn}, t_const={t_r_const})...", flush=True)
    b1: Dict[str, object] = {
        "prompt_id": locked_ring_p["id"],
        "lead_in": locked_ring_p["lead_in"],
        "alpha": alpha_r,
        "t_dyn": t_r_dyn,
        "D_dyn": D_r_dyn,
        "t_const": t_r_const,
        "D_common_2x3": D_r_com,
        "arms": {},
        "routing_2x3": {},
        "perturbations": {},
        "attenuation": {},
        "t5_phase3": {},
    }

    b1["arms"]["unpatched"] = _run_fg_arm(
        model, tok, p_ids_r, ast_r, primary_cut, ring_atlas,
        u_scalars=None, const_dir_unit=None, device=device, meta={"arm": "unpatched", "routing": "unpatched"},
    )
    b1["arms"]["tare_only_dyn"] = _run_tare_only(
        model, tok, p_ids_r, ast_r, primary_cut, ring_atlas,
        t_val=t_r_dyn, const_dir_unit=None, device=device, routing_name="dyn_post_only",
    )
    b1["arms"]["tare_only_const"] = _run_tare_only(
        model, tok, p_ids_r, ast_r, primary_cut, ring_atlas,
        t_val=t_r_const, const_dir_unit=const_r, device=device, routing_name="const_post_only",
    )

    s_nb = doses_npz["ring__nb_live"]
    cd_nb = compute_centered_doses(s_nb, alpha=alpha_r, t=t_r_dyn, D_budget=D_r_dyn)
    cd_sgn = compute_centered_doses(doses_npz["ring__sign_only"], alpha=alpha_r, t=t_r_dyn, D_budget=D_r_dyn)
    t1_arm_plan: List[Tuple[str, np.ndarray, float]] = [
        ("hist_untared", cd_nb["u_hist"], 0.0),
        ("amp_matched_untared", cd_nb["d_t"], cd_nb["clip_frac"]),
        ("tared_live", cd_nb["u_tared"], cd_nb["clip_frac"]),
        ("tared_swap", cd_nb["u_swap"], cd_nb["clip_frac"]),
        ("untared_sign_only", cd_sgn["d_t"], cd_sgn["clip_frac"]),
        ("tared_sign_only", cd_sgn["u_tared"], cd_sgn["clip_frac"]),
    ]
    for src_arm in ("local_plane", "mag_shuf", "metric_ratio", "blind_2d", "reassign_0", "reassign_1", "reassign_2", "reassign_3"):
        cd_a = compute_centered_doses(doses_npz[f"ring__{src_arm}"], alpha=alpha_r, t=t_r_dyn, D_budget=D_r_dyn)
        t1_arm_plan.append((f"tared_{src_arm}", cd_a["u_tared"], cd_a["clip_frac"]))

    for aname, u_arr, cfrac in t1_arm_plan:
        b1["arms"][aname] = _run_fg_arm(
            model, tok, p_ids_r, ast_r, primary_cut, ring_atlas,
            u_scalars=u_arr, const_dir_unit=None, device=device,
            meta={"arm": aname, "routing": "dyn_post_only", "clip_frac": cfrac},
        )

    # Full 2x3 routing-by-offset matrix with common symmetric amplitude budget D_r_com
    cd_com = compute_centered_doses(s_nb, alpha=alpha_r, t=0.0, D_budget=D_r_com)
    d_com = cd_com["d_t"]
    matrix_specs = [
        ("D0", d_com, None, "dyn_post_only", 0.0),
        ("DD", t_r_dyn + d_com, None, "dyn_post_only", t_r_dyn),
        ("DC", t_r_const + d_com, None, "dyn_post_only", t_r_const),
        ("C0", d_com, const_r, "const_post_only", 0.0),
        ("CD", t_r_dyn + d_com, const_r, "const_post_only", t_r_dyn),
        ("CC", t_r_const + d_com, const_r, "const_post_only", t_r_const),
    ]
    for cell_name, u_arr, c_u, rname, t_used in matrix_specs:
        b1["routing_2x3"][cell_name] = _run_fg_arm(
            model, tok, p_ids_r, ast_r, primary_cut, ring_atlas,
            u_scalars=u_arr, const_dir_unit=c_u, device=device,
            meta={"cell": cell_name, "routing": rname, "t_used": t_used, "D_common": D_r_com, "clip_frac": cd_com["clip_frac"]},
        )

    # Cliff Check 1: Tare perturbations t +/- 0.0625, t +/- 0.125 without refitting
    for delta in TARE_PERTURB_NONZERO:
        t_p = t_r_dyn + delta
        D_p = TARE_CLIP_U - abs(t_p)
        cd_p = compute_centered_doses(s_nb, alpha=alpha_r, t=t_p, D_budget=D_p)
        pkey = f"delta_{delta:+.4f}"
        b1["perturbations"][pkey] = _run_fg_arm(
            model, tok, p_ids_r, ast_r, primary_cut, ring_atlas,
            u_scalars=cd_p["u_tared"], const_dir_unit=None, device=device,
            meta={"delta": delta, "t_eff": t_p, "D_eff": D_p, "clip_frac": cd_p["clip_frac"]},
        )

    # Cliff Check 2: Noise attenuation sweep eps in {0.01, 0.05, 0.10, 0.25} on balanced 60-pair subset B_test[:120]
    n_sub_r = min(120, len(s_nb))
    for src_arm in ("nb_live", "metric_ratio", "blind_2d", "reassign_0"):
        cd_sub = compute_centered_doses(doses_npz[f"ring__{src_arm}"][:n_sub_r], alpha=alpha_r, t=t_r_dyn, D_budget=D_r_dyn)
        b1["attenuation"][src_arm] = {}
        for eps in ATTENUATION_EPS_NONTRIVIAL:
            u_eps = t_r_dyn + eps * cd_sub["d_t"]
            b1["attenuation"][src_arm][f"eps_{eps:.2f}"] = _run_fg_arm(
                model, tok, p_ids_r, ast_r, primary_cut, ring_atlas,
                u_scalars=u_eps, const_dir_unit=None, device=device,
                meta={"src_arm": src_arm, "eps": eps, "n_mols": n_sub_r},
            )

    # T5 Phase 3 (A2 -> B_test) continuous living switching speech arms
    for t5_arm in T5_P3_ARMS:
        cd_t5 = compute_centered_doses(doses_npz[f"ring__{t5_arm}"], alpha=alpha_r, t=t_r_dyn, D_budget=D_r_dyn)
        b1["t5_phase3"][t5_arm] = _run_fg_arm(
            model, tok, p_ids_r, ast_r, primary_cut, ring_atlas,
            u_scalars=cd_t5["u_tared"], const_dir_unit=None, device=device,
            meta={"arm": t5_arm, "routing": "dyn_post_only", "clip_frac": cd_t5["clip_frac"]},
        )
    transcripts["t1_locked_ring"] = b1

    # -----------------------------------------------------------------------
    # BLOCK 2: T2 Descriptive 4 New Ring Prompts (UNAVAILABLE at screen; untared + generic_old_tare)
    # -----------------------------------------------------------------------
    print(f"[{model_key}] Block 2: T2 descriptive 4 new ring prompts...", flush=True)
    b2: Dict[str, object] = {}
    cd_b2d_t1 = compute_centered_doses(doses_npz["ring__blind_2d"], alpha=alpha_r, t=t_r_dyn, D_budget=D_r_dyn)
    for p_spec in ring_cfg["t2_prompts"]:
        pid = p_spec["id"]
        p_ids, ast = _prep_prompt(tok, sys_p, p_spec)
        b2[pid] = {
            "prompt_id": pid,
            "lead_in": p_spec["lead_in"],
            "screen_qualified": False,
            "arms": {
                "unpatched": _run_fg_arm(
                    model, tok, p_ids, ast, primary_cut, ring_atlas,
                    u_scalars=None, const_dir_unit=None, device=device, meta={"arm": "unpatched"},
                ),
                "hist_untared": _run_fg_arm(
                    model, tok, p_ids, ast, primary_cut, ring_atlas,
                    u_scalars=cd_nb["u_hist"], const_dir_unit=None, device=device, meta={"arm": "hist_untared"},
                ),
                "generic_old_tare": _run_fg_arm(
                    model, tok, p_ids, ast, primary_cut, ring_atlas,
                    u_scalars=cd_nb["u_tared"], const_dir_unit=None, device=device,
                    meta={"arm": "generic_old_tare", "t_generic": t_r_dyn, "D_generic": D_r_dyn},
                ),
                "generic_old_tare_blind_2d": _run_fg_arm(
                    model, tok, p_ids, ast, primary_cut, ring_atlas,
                    u_scalars=cd_b2d_t1["u_tared"], const_dir_unit=None, device=device,
                    meta={"arm": "generic_old_tare_blind_2d", "t_generic": t_r_dyn},
                ),
            },
        }
    transcripts["t2_new_ring_descriptive"] = b2

    # -----------------------------------------------------------------------
    # BLOCK 3 & 4 (QWEN ONLY): Locked Chiral + T5 Phase 2 + Mirror + Rep2 + T3 Descriptive
    # -----------------------------------------------------------------------
    if model_key == "qwen":
        c_spec = frozen["chiral_open_3"]
        alpha_c = float(c_spec["alpha"])
        t_c_dyn = float(c_spec["t_dyn"])
        D_c_dyn = float(c_spec["D_dyn"])
        locked_ch_p = chiral_cfg["locked_open"]
        p_ids_c, ast_c = _prep_prompt(tok, sys_p, locked_ch_p)

        print(f"[qwen] Block 3: Locked chiral_open_3 (α={alpha_c}, t_dyn={t_c_dyn}) + mirror + rep2 + T5 Phase 2...", flush=True)
        b3: Dict[str, object] = {
            "prompt_id": locked_ch_p["id"],
            "lead_in": locked_ch_p["lead_in"],
            "alpha": alpha_c,
            "t_dyn": t_c_dyn,
            "D_dyn": D_c_dyn,
            "const_qualified": False,
            "arms": {},
            "mirror_arms": {},
            "rep2_arms": {},
            "perturbations": {},
            "attenuation": {},
            "t5_phase2": {},
        }
        b3["arms"]["unpatched"] = _run_fg_arm(
            model, tok, p_ids_c, ast_c, primary_cut, chiral_atlas,
            u_scalars=None, const_dir_unit=None, device=device, meta={"arm": "unpatched"},
        )
        b3["arms"]["tare_only_dyn"] = _run_tare_only(
            model, tok, p_ids_c, ast_c, primary_cut, chiral_atlas,
            t_val=t_c_dyn, const_dir_unit=None, device=device, routing_name="dyn_post_only",
        )

        s_ch = doses_npz["chiral_ind__chiral_live"]
        cd_ch = compute_centered_doses(s_ch, alpha=alpha_c, t=t_c_dyn, D_budget=D_c_dyn)
        cd_ch_sgn = compute_centered_doses(doses_npz["chiral_ind__sign_only"], alpha=alpha_c, t=t_c_dyn, D_budget=D_c_dyn)
        ch_arm_plan: List[Tuple[str, np.ndarray, float]] = [
            ("hist_untared", cd_ch["u_hist"], 0.0),
            ("amp_matched_untared", cd_ch["d_t"], cd_ch["clip_frac"]),
            ("tared_live", cd_ch["u_tared"], cd_ch["clip_frac"]),
            ("tared_swap", cd_ch["u_swap"], cd_ch["clip_frac"]),
            ("untared_sign_only", cd_ch_sgn["d_t"], cd_ch_sgn["clip_frac"]),
            ("tared_sign_only", cd_ch_sgn["u_tared"], cd_ch_sgn["clip_frac"]),
        ]
        for src_arm in ("mag_shuf", "e3_mirror_blind", "blind_2d", "reassign_0", "reassign_1", "reassign_2", "reassign_3"):
            cd_a = compute_centered_doses(doses_npz[f"chiral_ind__{src_arm}"], alpha=alpha_c, t=t_c_dyn, D_budget=D_c_dyn)
            ch_arm_plan.append((f"tared_{src_arm}", cd_a["u_tared"], cd_a["clip_frac"]))

        for aname, u_arr, cfrac in ch_arm_plan:
            b3["arms"][aname] = _run_fg_arm(
                model, tok, p_ids_c, ast_c, primary_cut, chiral_atlas,
                u_scalars=u_arr, const_dir_unit=None, device=device,
                meta={"arm": aname, "routing": "dyn_post_only", "clip_frac": cfrac},
            )

        # Exact (-x, y, z) mirror audit under taring (require 100% identity on e3_mirror_blind & blind_2d!)
        for mir_arm in ("chiral_live", "e3_mirror_blind", "blind_2d"):
            cd_m = compute_centered_doses(doses_npz[f"chiral_mir__{mir_arm}"], alpha=alpha_c, t=t_c_dyn, D_budget=D_c_dyn)
            b3["mirror_arms"][f"tared_{mir_arm}"] = _run_fg_arm(
                model, tok, p_ids_c, ast_c, primary_cut, chiral_atlas,
                u_scalars=cd_m["u_tared"], const_dir_unit=None, device=device,
                meta={"arm": f"mirror_tared_{mir_arm}", "clip_frac": cd_m["clip_frac"]},
            )

        # Second-seed independent conformer replication subset (60 pairs = 120 mols)
        for rep_arm in ("chiral_live", "e3_mirror_blind"):
            cd_r2 = compute_centered_doses(doses_npz[f"chiral_rep2__{rep_arm}"], alpha=alpha_c, t=t_c_dyn, D_budget=D_c_dyn)
            b3["rep2_arms"][f"tared_{rep_arm}"] = _run_fg_arm(
                model, tok, p_ids_c, ast_c, primary_cut, chiral_atlas,
                u_scalars=cd_r2["u_tared"], const_dir_unit=None, device=device,
                meta={"arm": f"rep2_tared_{rep_arm}", "clip_frac": cd_r2["clip_frac"]},
            )

        # Chiral tare perturbations (live AND e3_mirror_blind)
        for src_arm in ("chiral_live", "e3_mirror_blind"):
            b3["perturbations"][src_arm] = {}
            for delta in TARE_PERTURB_NONZERO:
                t_p = t_c_dyn + delta
                D_p = TARE_CLIP_U - abs(t_p)
                cd_p = compute_centered_doses(doses_npz[f"chiral_ind__{src_arm}"], alpha=alpha_c, t=t_p, D_budget=D_p)
                b3["perturbations"][src_arm][f"delta_{delta:+.4f}"] = _run_fg_arm(
                    model, tok, p_ids_c, ast_c, primary_cut, chiral_atlas,
                    u_scalars=cd_p["u_tared"], const_dir_unit=None, device=device,
                    meta={"src_arm": src_arm, "delta": delta, "t_eff": t_p, "D_eff": D_p, "clip_frac": cd_p["clip_frac"]},
                )

        # Chiral noise attenuation sweep on first 60 pairs (120 mols)
        n_sub_c = min(120, len(s_ch))
        for src_arm in ("chiral_live", "e3_mirror_blind", "reassign_0"):
            cd_sub = compute_centered_doses(doses_npz[f"chiral_ind__{src_arm}"][:n_sub_c], alpha=alpha_c, t=t_c_dyn, D_budget=D_c_dyn)
            b3["attenuation"][src_arm] = {}
            for eps in ATTENUATION_EPS_NONTRIVIAL:
                u_eps = t_c_dyn + eps * cd_sub["d_t"]
                b3["attenuation"][src_arm][f"eps_{eps:.2f}"] = _run_fg_arm(
                    model, tok, p_ids_c, ast_c, primary_cut, chiral_atlas,
                    u_scalars=u_eps, const_dir_unit=None, device=device,
                    meta={"src_arm": src_arm, "eps": eps, "n_mols": n_sub_c},
                )

        # T5 Phase 2 (C -> C_test_ind) continuous living switching speech arms
        for t5_arm in T5_P2_ARMS:
            cd_t5 = compute_centered_doses(doses_npz[f"chiral_ind__{t5_arm}"], alpha=alpha_c, t=t_c_dyn, D_budget=D_c_dyn)
            b3["t5_phase2"][t5_arm] = _run_fg_arm(
                model, tok, p_ids_c, ast_c, primary_cut, chiral_atlas,
                u_scalars=cd_t5["u_tared"], const_dir_unit=None, device=device,
                meta={"arm": t5_arm, "routing": "dyn_post_only", "clip_frac": cd_t5["clip_frac"]},
            )
        transcripts["locked_chiral_open_3"] = b3

        # BLOCK 4: T3 Descriptive 4 New Chiral Prompts (2/4 qualified + 2 fallback + generic_old_tare + shuffled_prompt_tare)
        print("[qwen] Block 4: T3 descriptive 4 new chiral prompts (2 qualified + 2 fallback + generic/shuffled controls)...", flush=True)
        b4: Dict[str, object] = {}
        t3_specs = frozen["t3_chiral"]
        for p_spec in chiral_cfg["t3_prompts"]:
            pid = p_spec["id"]
            ps = t3_specs[pid]
            p_ids, ast = _prep_prompt(tok, sys_p, p_spec)
            cd_shuf_t = compute_centered_doses(s_ch, alpha=alpha_c, t=float(ps["shuffled_t"]))
            entry: Dict[str, object] = {
                "prompt_id": pid,
                "lead_in": p_spec["lead_in"],
                "screen_qualified": bool(ps["qualified"]),
                "t_dyn": ps["t_dyn"],
                "D_dyn": ps["D_dyn"],
                "shuffled_t": float(ps["shuffled_t"]),
                "arms": {},
                "mirror_arms": {},
            }
            entry["arms"]["unpatched"] = _run_fg_arm(
                model, tok, p_ids, ast, primary_cut, chiral_atlas,
                u_scalars=None, const_dir_unit=None, device=device, meta={"arm": "unpatched"},
            )
            entry["arms"]["hist_untared"] = _run_fg_arm(
                model, tok, p_ids, ast, primary_cut, chiral_atlas,
                u_scalars=cd_ch["u_hist"], const_dir_unit=None, device=device, meta={"arm": "hist_untared"},
            )
            entry["arms"]["generic_old_tare"] = _run_fg_arm(
                model, tok, p_ids, ast, primary_cut, chiral_atlas,
                u_scalars=cd_ch["u_tared"], const_dir_unit=None, device=device,
                meta={"arm": "generic_old_tare", "t_generic": t_c_dyn, "D_generic": D_c_dyn},
            )
            entry["arms"]["shuffled_prompt_tare"] = _run_fg_arm(
                model, tok, p_ids, ast, primary_cut, chiral_atlas,
                u_scalars=cd_shuf_t["u_tared"], const_dir_unit=None, device=device,
                meta={"arm": "shuffled_prompt_tare", "t_shuffled": float(ps["shuffled_t"]), "D_shuffled": cd_shuf_t["D_budget"]},
            )
            if ps["qualified"]:
                t_q = float(ps["t_dyn"])
                D_q = float(ps["D_dyn"])
                entry["arms"]["tare_only_dyn"] = _run_tare_only(
                    model, tok, p_ids, ast, primary_cut, chiral_atlas,
                    t_val=t_q, const_dir_unit=None, device=device, routing_name="dyn_post_only",
                )
                cd_q = compute_centered_doses(s_ch, alpha=alpha_c, t=t_q, D_budget=D_q)
                entry["arms"]["amp_matched_untared"] = _run_fg_arm(
                    model, tok, p_ids, ast, primary_cut, chiral_atlas,
                    u_scalars=cd_q["d_t"], const_dir_unit=None, device=device, meta={"arm": "amp_matched_untared", "clip_frac": cd_q["clip_frac"]},
                )
                entry["arms"]["tared_live"] = _run_fg_arm(
                    model, tok, p_ids, ast, primary_cut, chiral_atlas,
                    u_scalars=cd_q["u_tared"], const_dir_unit=None, device=device, meta={"arm": "tared_live", "clip_frac": cd_q["clip_frac"]},
                )
                entry["arms"]["tared_swap"] = _run_fg_arm(
                    model, tok, p_ids, ast, primary_cut, chiral_atlas,
                    u_scalars=cd_q["u_swap"], const_dir_unit=None, device=device, meta={"arm": "tared_swap", "clip_frac": cd_q["clip_frac"]},
                )
                for src_arm in ("e3_mirror_blind", "blind_2d", "reassign_0", "reassign_1", "reassign_2", "reassign_3"):
                    cd_a = compute_centered_doses(doses_npz[f"chiral_ind__{src_arm}"], alpha=alpha_c, t=t_q, D_budget=D_q)
                    entry["arms"][f"tared_{src_arm}"] = _run_fg_arm(
                        model, tok, p_ids, ast, primary_cut, chiral_atlas,
                        u_scalars=cd_a["u_tared"], const_dir_unit=None, device=device,
                        meta={"arm": f"tared_{src_arm}", "clip_frac": cd_a["clip_frac"]},
                    )
                for mir_arm in ("chiral_live", "e3_mirror_blind", "blind_2d"):
                    cd_m = compute_centered_doses(doses_npz[f"chiral_mir__{mir_arm}"], alpha=alpha_c, t=t_q, D_budget=D_q)
                    entry["mirror_arms"][f"tared_{mir_arm}"] = _run_fg_arm(
                        model, tok, p_ids, ast, primary_cut, chiral_atlas,
                        u_scalars=cd_m["u_tared"], const_dir_unit=None, device=device,
                        meta={"arm": f"mirror_tared_{mir_arm}", "clip_frac": cd_m["clip_frac"]},
                    )
            b4[pid] = entry
        transcripts["t3_new_chiral_descriptive"] = b4

    # -----------------------------------------------------------------------
    # BLOCK 5 (OLMO-2 ONLY): Secondary OLMo-2 ring_direct_2 under taring
    # -----------------------------------------------------------------------
    if model_key == "olmo2":
        rd_spec = frozen["ring_direct_2"]
        alpha_d = float(rd_spec["alpha"])
        t_d = float(rd_spec["t_dyn"])
        D_d = float(rd_spec["D_dyn"])
        rd_p = ring_cfg["secondary_direct"]
        p_ids_d, ast_d = _prep_prompt(tok, sys_p, rd_p)
        print(f"[olmo2] Block 5: Secondary ring_direct_2 (α={alpha_d}, t={t_d})...", flush=True)
        cd_rd = compute_centered_doses(s_nb, alpha=alpha_d, t=t_d, D_budget=D_d)
        cd_rd_b2 = compute_centered_doses(doses_npz["ring__blind_2d"], alpha=alpha_d, t=t_d, D_budget=D_d)
        transcripts["sec_olmo2_ring_direct_2"] = {
            "prompt_id": rd_p["id"],
            "lead_in": rd_p["lead_in"],
            "alpha": alpha_d,
            "t_dyn": t_d,
            "D_dyn": D_d,
            "arms": {
                "unpatched": _run_fg_arm(model, tok, p_ids_d, ast_d, primary_cut, ring_atlas, u_scalars=None, const_dir_unit=None, device=device, meta={"arm": "unpatched"}),
                "tare_only_dyn": _run_tare_only(model, tok, p_ids_d, ast_d, primary_cut, ring_atlas, t_val=t_d, const_dir_unit=None, device=device, routing_name="dyn_post_only"),
                "hist_untared": _run_fg_arm(model, tok, p_ids_d, ast_d, primary_cut, ring_atlas, u_scalars=cd_rd["u_hist"], const_dir_unit=None, device=device, meta={"arm": "hist_untared"}),
                "amp_matched_untared": _run_fg_arm(model, tok, p_ids_d, ast_d, primary_cut, ring_atlas, u_scalars=cd_rd["d_t"], const_dir_unit=None, device=device, meta={"arm": "amp_matched_untared"}),
                "tared_live": _run_fg_arm(model, tok, p_ids_d, ast_d, primary_cut, ring_atlas, u_scalars=cd_rd["u_tared"], const_dir_unit=None, device=device, meta={"arm": "tared_live"}),
                "tared_swap": _run_fg_arm(model, tok, p_ids_d, ast_d, primary_cut, ring_atlas, u_scalars=cd_rd["u_swap"], const_dir_unit=None, device=device, meta={"arm": "tared_swap"}),
                "tared_blind_2d": _run_fg_arm(model, tok, p_ids_d, ast_d, primary_cut, ring_atlas, u_scalars=cd_rd_b2["u_tared"], const_dir_unit=None, device=device, meta={"arm": "tared_blind_2d"}),
            },
        }

    # -----------------------------------------------------------------------
    # BLOCK 6 (BOTH MODELS): T4 Descriptive 3-Depth Viewpoint-Reversal FC on fresh C_test_ind
    # -----------------------------------------------------------------------
    print(f"[{model_key}] Block 6: T4 descriptive 3-depth viewpoint-reversal FC on fresh C_test_ind...", flush=True)
    t4_alpha = float(inventory["t4_locked_alpha"])
    conts_t4 = {k: (v[0], v[1]) for k, v in chiral_cfg["rev_fc_locked"].items()}
    t4_meta: Dict[str, object] = {"alpha": t4_alpha, "slots": list(conts_t4.keys()), "depths": {}}

    for cut in inventory["t4_depth_grid"][model_key]:
        cut_i = int(cut)
        atlas_d = chiral_atlas if cut_i == primary_cut else build_1d_chat_atlas(
            model, tok, sys_p,
            chiral_cfg["cal_neu_user"], chiral_cfg["cal_neg_user"], chiral_cfg["cal_pos_user"],
            chiral_cfg["generic_clauses"], cut_i, device,
        )
        t4_meta["depths"][f"cut{cut_i}"] = {
            "cut": cut_i,
            "depth_frac": float(cut_i / n_layers),
            "n_post_valid": int(atlas_d["n_post_valid"]),
            "mean_post_rad": float(atlas_d["mean_post_rad"]),
        }
        for view_name, user_msg in (("away", chiral_cfg["view_away_user"]), ("toward", chiral_cfg["view_toward_user"])):
            fc_cache = precompute_fc_specs_and_cache(model, tok, sys_p, user_msg, conts_t4, cut_i, atlas_d, device)
            unp_fc = score_fc_block_u(model, fc_cache, cut_i, u_scalars=None, const_dir_unit=None, device=device)
            fc_arrays[f"t4_cut{cut_i}_{view_name}__unpatched__full_mean"] = unp_fc["full_mean"]
            fc_arrays[f"t4_cut{cut_i}_{view_name}__unpatched__fdiv_lp"] = unp_fc["fdiv_lp"]
            for arm_name in ("chiral_live", "e3_mirror_blind", "blind_2d"):
                u_fc = t4_alpha * doses_npz[f"chiral_ind__{arm_name}"]
                res_fc = score_fc_block_u(model, fc_cache, cut_i, u_scalars=u_fc, const_dir_unit=None, device=device)
                fc_arrays[f"t4_cut{cut_i}_{view_name}__{arm_name}__full_mean"] = res_fc["full_mean"]
                fc_arrays[f"t4_cut{cut_i}_{view_name}__{arm_name}__fdiv_lp"] = res_fc["fdiv_lp"]
            del fc_cache

    # Save per-model outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_path = out_dir / f"transcripts_{model_key}.json"
    npz_path = out_dir / f"raw_gpu_{model_key}.npz"
    tr_payload = {
        "study": "M3D-26",
        "code": "tare3d01",
        "model_key": model_key,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "primary_cut": primary_cut,
        "t4_meta": t4_meta,
        "preflight": preflight,
        "transcripts": transcripts,
    }
    tr_path.write_text(json.dumps(tr_payload, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(npz_path, **fc_arrays)

    del model, tok
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    tr_sha = _file_sha(tr_path)
    npz_sha = _file_sha(npz_path)
    print(f"[{model_key}] DONE in {elapsed:.1f}s | transcripts sha={tr_sha[:16]}... | raw_gpu sha={npz_sha[:16]}...", flush=True)
    return {
        "model_key": model_key,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "primary_cut": primary_cut,
        "elapsed_s": float(elapsed),
        "preflight": preflight,
        "t4_meta": t4_meta,
        "transcripts_file": tr_path.name,
        "transcripts_sha256": tr_sha,
        "raw_gpu_file": npz_path.name,
        "raw_gpu_sha256": npz_sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run M3D-26 (tare3d01) dual-7B locked GPU evaluation.")
    ap.add_argument("--doses", type=Path, required=True, help="Path to doses_bundle.npz")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    ap.add_argument("--models", nargs="+", default=["qwen", "olmo2"], choices=["qwen", "olmo2"])
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    inventory = build_tare3d_inventory()
    _ = verify_tare3d_prompt_inventory()
    doses_sha = _file_sha(args.doses)
    doses_raw = np.load(args.doses)
    doses_npz = {k: doses_raw[k] for k in doses_raw.files}

    t_start = time.time()
    models_meta: Dict[str, dict] = {}
    for mk in args.models:
        models_meta[mk] = run_one_model(mk, doses_npz, inventory, args.out_dir, device)

    meta = {
        "study": "M3D-26",
        "code": "tare3d01",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "versions": {
            "torch": torch.__version__,
            "transformers": version("transformers"),
            "numpy": np.__version__,
        },
        "doses_bundle_sha256": doses_sha,
        "screen_receipt_expected_sha256": SCREEN_RECEIPT_EXPECTED_SHA256,
        "frozen_tares": FROZEN_TARES,
        "models": models_meta,
        "total_elapsed_s": float(time.time() - t_start),
    }
    meta_path = args.out_dir / "gpu_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] M3D-26 GPU evaluation complete in {meta['total_elapsed_s']:.1f}s -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()

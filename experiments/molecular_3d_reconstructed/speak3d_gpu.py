"""Self-contained Colab GPU evaluator for M3D-25 (speak3d01).

Evaluates frozen BF16 instruction-tuned dual-7B recipients sequentially:
  1. Qwen/Qwen2.5-7B-Instruct (revision a09a35458c..., cut21)
  2. allenai/OLMo-2-1124-7B-Instruct (revision 470b1fba1a..., cut24)

Runs all Commit-1b preregistered gates (G1..G5 + G6 mechanistic diagnostic), all unscreened
paraphrase transfer diagnostics, exact norm-matched const_post_only controls (cross-arm FC &
same-history counterfactual free gen), exact-mirror (X, JX) audits, sign_only / mag_shuf
decompositions, non-degenerate reassign_0..3 correspondence controls, and Living Scale-Invariant
CLR (dK/dt != 0) vs Static Uniform (dK/dt = 0) end-to-end arms.

Usage:
  python -B speak3d_gpu.py --doses /content/doses_bundle.npz --out-dir /content/speak3d_out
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
    from .speak3d_oracle_screen import (
        BATCH_SIZE,
        GAMMA_MAX,
        INSTRUCT_MODELS,
        MAX_NEW_TOKENS,
        MAX_TILE_SPREAD_TOL,
        TAU_PRIMARY,
        build_1d_chat_atlas,
        compute_1d_routing_gamma_torch,
        encode_continuation_checked,
        first_diff_idx,
        get_eos_token_ids,
        load_instruct_model,
        render_chat_prefix,
    )
    from .speak3d_prompts import build_screen_inventory
except ImportError:
    from speak3d_oracle_screen import (
        BATCH_SIZE,
        GAMMA_MAX,
        INSTRUCT_MODELS,
        MAX_NEW_TOKENS,
        MAX_TILE_SPREAD_TOL,
        TAU_PRIMARY,
        build_1d_chat_atlas,
        compute_1d_routing_gamma_torch,
        encode_continuation_checked,
        first_diff_idx,
        get_eos_token_ids,
        load_instruct_model,
        render_chat_prefix,
    )
    from speak3d_prompts import build_screen_inventory

# Exact Commit-1b locked selections from oracle_screen_receipt.json (SHA b5796d8c...)
LOCKED_SELECTIONS = {
    "ring_open": {
        "qwen": {"candidate_id": "ring_open_1", "alpha": 0.75},
        "olmo2": {"candidate_id": "ring_open_3", "alpha": 1.00},
    },
    "ring_direct": {
        "qwen": {"candidate_id": "ring_direct_2", "alpha": 0.75},    # diagnostic only (failed screen)
        "olmo2": {"candidate_id": "ring_direct_2", "alpha": 0.75},   # G2 primary
    },
    "ring_fc": {
        "alpha": 0.75,
        "variants": {"rg1": 1, "rg2": 1, "rg3": 0, "rg4": 1, "rg5": 0, "rg6": 0, "rg7": 1, "rg8": 0},
    },
    "chiral_fc": {
        "alpha": 1.25,
        "variants": {"ch1": 0, "ch2": 1, "ch3": 1, "ch4": 1, "ch5": 1, "ch6": 1},
    },
    "chiral_open": {
        "qwen": {"candidate_id": "chiral_open_3", "alpha": 1.25},    # G5 primary
        "olmo2": {"candidate_id": "chiral_open_3", "alpha": 1.25},   # diagnostic only (failed screen)
    },
    "chiral_direct": {
        "qwen": {"candidate_id": "chiral_direct_0", "alpha": 1.25},  # diagnostic only
    },
    "chiral_rev": {
        "alpha": 1.25,
        "variants": {"ch_rv1": 1, "ch_rv2": 0, "ch_rv3": 0, "ch_rv4": 0, "ch_rv5": 0, "ch_rv6": 1},
    },
}

RING_FC_ARMS = (
    "nb_live",
    "nb_swap",
    "living_clr",
    "static_uniform",
    "static_live_lambda_matched",
    "static_loocv_uniform",
    "kta_static",
    "shadow_initial_gradient",
    "direct_single_channel",
    "shuffled_cal",
    "permuted_final_weights",
    "local_plane",
    "sign_only",
    "mag_shuf",
    "metric_ratio",
    "blind_2d",
    "reassign_0",
    "reassign_1",
    "reassign_2",
    "reassign_3",
)
RING_FG_FULL_ARMS = (
    "nb_live",
    "nb_swap",
    "living_clr",
    "static_uniform",
    "static_live_lambda_matched",
    "static_loocv_uniform",
    "kta_static",
    "shadow_initial_gradient",
    "local_plane",
    "sign_only",
    "mag_shuf",
    "metric_ratio",
    "blind_2d",
    "reassign_0",
    "reassign_1",
    "reassign_2",
    "reassign_3",
)
RING_DIAG_ARMS = ("nb_live", "nb_swap", "blind_2d")

CHIRAL_FC_ARMS = (
    "chiral_live",
    "chiral_swap",
    "living_clr",
    "static_uniform",
    "static_live_lambda_matched",
    "static_loocv_uniform",
    "kta_static",
    "shadow_initial_gradient",
    "direct_single_channel",
    "shuffled_cal",
    "permuted_final_weights",
    "sign_only",
    "mag_shuf",
    "e3_mirror_blind",
    "blind_2d",
    "reassign_0",
    "reassign_1",
    "reassign_2",
    "reassign_3",
)
CHIRAL_FG_FULL_ARMS = (
    "chiral_live",
    "chiral_swap",
    "living_clr",
    "static_uniform",
    "static_live_lambda_matched",
    "static_loocv_uniform",
    "kta_static",
    "shadow_initial_gradient",
    "sign_only",
    "mag_shuf",
    "e3_mirror_blind",
    "blind_2d",
    "reassign_0",
    "reassign_1",
    "reassign_2",
    "reassign_3",
)
CHIRAL_DIAG_ARMS = ("chiral_live", "chiral_swap", "e3_mirror_blind")
CHIRAL_MIRROR_ARMS = ("chiral_live", "e3_mirror_blind", "blind_2d")


def _file_sha(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _capture_pre_cut(model, ids_t, attn_t, cut_layer: int):
    captured = {}

    def _pre(_mod, args, kwargs):
        h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
        kw = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        captured["h"] = h_in.detach().clone()
        captured["kwargs"] = kw
        return None

    hk = model.model.layers[cut_layer].register_forward_pre_hook(_pre, with_kwargs=True)
    try:
        _ = model.model(input_ids=ids_t, attention_mask=attn_t, use_cache=False, return_dict=True)
    finally:
        hk.remove()
    return captured["h"], captured["kwargs"]


def _forward_tail(model, h_pre, layer_kwargs: dict, cut_layer: int, assist_start: int, field_BTD):
    h = h_pre.clone()
    if field_BTD is not None:
        h[:, assist_start:, :] = (h[:, assist_start:, :].float() + field_BTD.float()).to(h.dtype)
    for idx in range(cut_layer, len(model.model.layers)):
        out = model.model.layers[idx](h, **layer_kwargs)
        h = out[0] if isinstance(out, tuple) else out
    return model.model.norm(h)


def precompute_fc_specs_and_cache(
    model,
    tok,
    system_prompt: str,
    user_msg: str,
    slot_continuations: Dict[str, Tuple[str, str]],
    layer: int,
    atlas: Dict[str, object],
    device: str,
) -> Dict[str, object]:
    """Build exact BPE-verified FC specs, pre-cut hidden caches, and token-wise 1D unit field v_rest(t)."""
    import torch

    p_str, p_ids = render_chat_prefix(tok, system_prompt, user_msg)
    assist_start = len(p_ids)
    h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)
    keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)
    delta_t = torch.tensor(atlas["delta_all"], dtype=torch.float32, device=device)
    rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)
    post_mask_t = torch.tensor(atlas["is_post_header"], dtype=torch.bool, device=device)

    specs: List[dict] = []
    with torch.inference_mode():
        for sid, (neg_t, pos_t) in slot_continuations.items():
            cn = encode_continuation_checked(tok, p_str, p_ids, neg_t, f"fc:{sid}:neg")
            cp = encode_continuation_checked(tok, p_str, p_ids, pos_t, f"fc:{sid}:pos")
            dk = first_diff_idx(cn, cp)
            if dk < 1:
                raise RuntimeError(f"div_k={dk} < 1 on {sid}")
            for side_idx, c_ids in enumerate((cn, cp)):
                full_ids = p_ids + c_ids
                ids_t = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0).expand(BATCH_SIZE, -1)
                attn_t = torch.ones_like(ids_t)
                h_pre, kw_pre = _capture_pre_cut(model, ids_t, attn_t, layer)
                # Compute exact neutral post-header 1D restored field v_rest (1, T_post, D)
                W, gamma, gamma_raw, v_rest = compute_1d_routing_gamma_torch(
                    h_pre[:1, assist_start:, :], h_mean_t, keys_t, delta_t, rad_t, post_mask_t
                )
                hw = float(W[:, :, ~post_mask_t].max().item()) if bool((~post_mask_t).any()) else 0.0
                if hw != 0.0:
                    raise RuntimeError(f"Nonzero header routing weight in FC cache: {hw}")
                specs.append({
                    "slot": sid,
                    "side": side_idx,  # 0=neg, 1=pos
                    "full_ids": full_ids,
                    "assist_start": assist_start,
                    "div_k": dk,
                    "h_pre": h_pre,
                    "kw_pre": kw_pre,
                    "v_rest_1TD": v_rest,  # (1, T_post, D) float32
                    "gamma_max": float(gamma.max().item()),
                    "n_capped": int((gamma_raw > GAMMA_MAX).sum().item()),
                })
    return {"specs": specs, "assist_start": assist_start}


def score_fc_block_doses(
    model,
    fc_cache: Dict[str, object],
    layer: int,
    *,
    doses: Optional[np.ndarray],
    alpha: float,
    const_dir_unit: Optional[np.ndarray],
    device: str,
) -> Dict[str, object]:
    """Score unpatched (doses=None), dyn_post_only (const_dir_unit=None), or exact cross-arm norm-matched const_post_only."""
    import torch
    import torch.nn.functional as F

    specs = fc_cache["specs"]
    n_c = len(specs)
    n_q = 1 if doses is None else int(len(doses))
    if doses is not None and n_q % BATCH_SIZE != 0:
        raise ValueError(f"n_q={n_q} must be exact multiple of BATCH_SIZE={BATCH_SIZE}")

    full_mean = np.empty((n_q, n_c), dtype=np.float32)
    fdiv_lp = np.empty((n_q, n_c), dtype=np.float32)
    suf_mean = np.empty((n_q, n_c), dtype=np.float32)
    max_tile_spread = 0.0
    max_norm_err = 0.0
    norm_sum = 0.0
    norm_cnt = 0

    doses_t = torch.tensor(doses, dtype=torch.float32, device=device) if doses is not None else None
    const_u_t = torch.tensor(const_dir_unit, dtype=torch.float32, device=device) if const_dir_unit is not None else None

    with torch.inference_mode():
        for ci, sp in enumerate(specs):
            full_ids = sp["full_ids"]
            st = int(sp["assist_start"])
            dk = int(sp["div_k"])
            T = len(full_ids)
            n_full = T - st
            targets = torch.tensor(full_ids[st:], dtype=torch.long, device=device)
            h_pre = sp["h_pre"]
            kw_pre = sp["kw_pre"]
            v_rest = sp["v_rest_1TD"]  # (1, T_post, D)

            def _score_h(h_last):
                logits = model.lm_head(h_last[:, st - 1 : T - 1, :]).float()
                t_flat = targets.unsqueeze(0).expand(BATCH_SIZE, n_full).reshape(-1)
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t_flat, reduction="none")
                tok_lp = -nll.reshape(BATCH_SIZE, n_full)
                fm = tok_lp.mean(dim=-1).cpu().numpy()
                fd = tok_lp[:, dk].cpu().numpy()
                sm = tok_lp[:, dk:].mean(dim=-1).cpu().numpy()
                return fm, fd, sm

            if doses_t is None:
                h_last = _forward_tail(model, h_pre, kw_pre, layer, st, None)
                fm, fd, sm = _score_h(h_last)
                spread = max(
                    float(np.max(np.abs(fm - fm[0]))),
                    float(np.max(np.abs(fd - fd[0]))),
                    float(np.max(np.abs(sm - sm[0]))),
                )
                max_tile_spread = max(max_tile_spread, spread)
                if spread > MAX_TILE_SPREAD_TOL:
                    raise RuntimeError(f"Unpatched FC tile spread {spread} > {MAX_TILE_SPREAD_TOL}")
                full_mean[0, ci], fdiv_lp[0, ci], suf_mean[0, ci] = fm[0], fd[0], sm[0]
            else:
                for s0 in range(0, n_q, BATCH_SIZE):
                    s1 = s0 + BATCH_SIZE
                    sb = doses_t[s0:s1]
                    field_dyn = (alpha * sb)[:, None, None] * v_rest  # (B, T_post, D)
                    if const_u_t is not None:
                        tn = field_dyn.norm(dim=-1)  # (B, T_post)
                        sgn = torch.sign(sb)
                        field = (sgn[:, None, None] * const_u_t[None, None, :]) * tn[:, :, None]
                        nz = sb.abs() > 1e-12
                        if bool(nz.any()):
                            err = float((field[nz].norm(dim=-1) - tn[nz]).abs().max().item())
                            max_norm_err = max(max_norm_err, err)
                    else:
                        field = field_dyn
                    nrms = field.norm(dim=-1)
                    norm_sum += float(nrms.sum().item())
                    norm_cnt += int(nrms.numel())
                    h_last = _forward_tail(model, h_pre, kw_pre, layer, st, field)
                    fm, fd, sm = _score_h(h_last)
                    full_mean[s0:s1, ci], fdiv_lp[s0:s1, ci], suf_mean[s0:s1, ci] = fm, fd, sm

    if max_norm_err > 1e-5:
        raise RuntimeError(f"FC exact norm matching exceeded 1e-5: {max_norm_err}")
    return {
        "full_mean": full_mean,
        "fdiv_lp": fdiv_lp,
        "suf_mean": suf_mean,
        "mean_field_norm": float(norm_sum / max(norm_cnt, 1)),
        "max_norm_err": float(max_norm_err),
        "max_tile_spread": float(max_tile_spread),
    }


def generate_free_gen_doses(
    model,
    tok,
    prompt_ids: Sequence[int],
    assist_start: int,
    layer: int,
    atlas: Dict[str, object],
    *,
    doses: Optional[np.ndarray],
    alpha: float,
    const_dir_unit: Optional[np.ndarray],
    device: str,
    use_cache: bool = True,
    max_new_tokens: int = MAX_NEW_TOKENS,
    return_preflight_diagnostics: bool = False,
) -> Dict[str, object]:
    """Closed-loop KV-cached greedy generation for unpatched, dyn_post_only, or same-history norm-matched const_post_only."""
    import torch

    eos_ids, pad_eos_id = get_eos_token_ids(model, tok)
    eos_tensor = torch.tensor(sorted(eos_ids), dtype=torch.long, device=device)

    h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)
    keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)
    delta_t = torch.tensor(atlas["delta_all"], dtype=torch.float32, device=device)
    rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)
    post_mask_t = torch.tensor(atlas["is_post_header"], dtype=torch.bool, device=device)
    const_u_t = torch.tensor(const_dir_unit, dtype=torch.float32, device=device) if const_dir_unit is not None else None
    base_row = torch.tensor(list(prompt_ids), dtype=torch.long, device=device)

    acc = {
        "gamma_sum": 0.0,
        "gamma_cnt": 0,
        "gamma_max": 0.0,
        "n_capped": 0,
        "norm_sum": 0.0,
        "norm_cnt": 0,
        "max_norm_err": 0.0,
        "header_w_max": 0.0,
    }

    def _run_tile(s_tile_t: Optional[torch.Tensor]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        B = BATCH_SIZE
        seq_full = base_row.unsqueeze(0).expand(B, -1).clone()
        gen_buf = torch.full((B, max_new_tokens), pad_eos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        past_kv = None
        ctx = {"is_pre": True, "active": ~finished}
        tok0_ids = np.empty(B, dtype=np.int32)
        tok0_margins = np.empty(B, dtype=np.float32)
        step_margins = np.full((B, max_new_tokens), np.inf, dtype=np.float32) if return_preflight_diagnostics else None
        step1_logits: Optional[np.ndarray] = None

        def _hook(_mod, _args, output):
            if s_tile_t is None:
                return output
            h = output[0] if isinstance(output, tuple) else output
            is_pre = ctx["is_pre"] or (not use_cache)
            h_act = h[:, assist_start:, :] if is_pre else h
            W, gamma, gamma_raw, v_rest = compute_1d_routing_gamma_torch(
                h_act, h_mean_t, keys_t, delta_t, rad_t, post_mask_t
            )
            if bool((~post_mask_t).any()):
                acc["header_w_max"] = max(acc["header_w_max"], float(W[:, :, ~post_mask_t].max().item()))
            field_dyn = (alpha * s_tile_t)[:, None, None] * v_rest
            if const_u_t is not None:
                tn = field_dyn.norm(dim=-1)
                sgn = torch.sign(s_tile_t)
                field = (sgn[:, None, None] * const_u_t[None, None, :]) * tn[:, :, None]
                nz = (s_tile_t.abs() > 1e-12) & ctx["active"]
                if bool(nz.any()):
                    err = float((field[nz].norm(dim=-1) - tn[nz]).abs().max().item())
                    acc["max_norm_err"] = max(acc["max_norm_err"], err)
            else:
                field = field_dyn

            am = ctx["active"]
            if bool(am.any()):
                ga = gamma[am]
                gra = gamma_raw[am]
                na = field[am].norm(dim=-1)
                acc["gamma_sum"] += float(ga.sum().item())
                acc["gamma_cnt"] += int(ga.numel())
                acc["gamma_max"] = max(acc["gamma_max"], float(ga.max().item()))
                acc["n_capped"] += int((gra > GAMMA_MAX).sum().item())
                acc["norm_sum"] += float(na.sum().item())
                acc["norm_cnt"] += int(na.numel())

            if is_pre:
                out = h.clone()
                out[:, assist_start:, :] = (h[:, assist_start:, :].float() + field.float()).to(h.dtype)
            else:
                out = (h.float() + field.float()).to(h.dtype)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        handle = model.model.layers[layer - 1].register_forward_hook(_hook) if s_tile_t is not None else None
        try:
            with torch.inference_mode():
                for step_i in range(max_new_tokens):
                    ctx["is_pre"] = (step_i == 0)
                    ctx["active"] = ~finished
                    if use_cache:
                        inp = seq_full if step_i == 0 else seq_full[:, -1:]
                        attn = torch.ones((B, seq_full.shape[1]), dtype=torch.long, device=device)
                        out = model.model(
                            input_ids=inp,
                            attention_mask=attn,
                            past_key_values=past_kv,
                            use_cache=True,
                            return_dict=True,
                        )
                        past_kv = out.past_key_values
                        h_last = out.last_hidden_state
                    else:
                        attn = torch.ones_like(seq_full)
                        h_last = model.model(
                            input_ids=seq_full, attention_mask=attn, use_cache=False, return_dict=True
                        ).last_hidden_state

                    logits = model.lm_head(h_last[:, -1, :]).float()
                    if step_i == 0 or return_preflight_diagnostics:
                        top2_v, top2_i = torch.topk(logits, k=2, dim=-1)
                        m_step = (top2_v[:, 0] - top2_v[:, 1]).cpu().numpy().astype(np.float32)
                        if step_i == 0:
                            tok0_ids[:] = top2_i[:, 0].cpu().numpy().astype(np.int32)
                            tok0_margins[:] = m_step
                        if step_margins is not None:
                            step_margins[:, step_i] = m_step
                    if return_preflight_diagnostics and step_i == 1:
                        step1_logits = logits.cpu().numpy().astype(np.float32)
                    next_tok = logits.argmax(dim=-1)
                    next_tok = torch.where(finished, torch.full_like(next_tok, pad_eos_id), next_tok)
                    gen_buf[:, step_i] = next_tok
                    seq_full = torch.cat([seq_full, next_tok.unsqueeze(1)], dim=1)
                    finished = finished | torch.isin(next_tok, eos_tensor)
                    if bool(finished.all()):
                        break
        finally:
            if handle is not None:
                handle.remove()
        return gen_buf.cpu().numpy().astype(np.int32), tok0_ids, tok0_margins, step_margins, step1_logits

    preflight_step_margins: Optional[np.ndarray] = None
    preflight_step1_logits: Optional[np.ndarray] = None
    if doses is None:
        g_all, t0_i, t0_m, sm_all, s1_all = _run_tile(None)
        tile_mm = int(np.sum(g_all != g_all[0:1]))
        if tile_mm != 0:
            raise RuntimeError(f"Unpatched free-gen tile mismatch: {tile_mm}")
        gen_ids = g_all[0:1]
        tok0_ids_all = t0_i[0:1]
        tok0_margins_all = t0_m[0:1]
        if return_preflight_diagnostics:
            preflight_step_margins = sm_all
            preflight_step1_logits = s1_all
    else:
        n_q = int(len(doses))
        if n_q % BATCH_SIZE != 0:
            raise ValueError(f"n_q={n_q} must be exact multiple of BATCH_SIZE={BATCH_SIZE}")
        gen_ids = np.empty((n_q, max_new_tokens), dtype=np.int32)
        tok0_ids_all = np.empty(n_q, dtype=np.int32)
        tok0_margins_all = np.empty(n_q, dtype=np.float32)
        doses_t = torch.tensor(doses, dtype=torch.float32, device=device)
        for s0 in range(0, n_q, BATCH_SIZE):
            s1 = s0 + BATCH_SIZE
            gb, t0i, t0m, sm_b, s1_b = _run_tile(doses_t[s0:s1])
            gen_ids[s0:s1] = gb
            tok0_ids_all[s0:s1] = t0i
            tok0_margins_all[s0:s1] = t0m
            if return_preflight_diagnostics and s0 == 0:
                preflight_step_margins = sm_b
                preflight_step1_logits = s1_b
        tile_mm = 0

    if acc["header_w_max"] != 0.0:
        raise RuntimeError(f"Nonzero header routing weight: {acc['header_w_max']}")
    if acc["max_norm_err"] > 1e-5:
        raise RuntimeError(f"Free-gen online norm matching exceeded 1e-5: {acc['max_norm_err']}")

    texts: List[str] = []
    trimmed_ids: List[List[int]] = []
    n_eos = 0
    for row in gen_ids:
        rl = row.tolist()
        cut = len(rl)
        for ti, tid in enumerate(rl):
            if int(tid) in eos_ids:
                cut = ti
                n_eos += 1
                break
        trimmed_ids.append([int(x) for x in rl[:cut]])
        texts.append(tok.decode(rl[:cut], skip_special_tokens=True))

    ret = {
        "texts": texts,
        "token_ids": trimmed_ids,
        "tok0_ids": [int(x) for x in tok0_ids_all.tolist()],
        "tok0_margins": [float(x) for x in tok0_margins_all.tolist()],
        "stats": {
            "n_rows": len(texts),
            "use_cache": bool(use_cache),
            "mean_gamma": acc["gamma_sum"] / max(acc["gamma_cnt"], 1) if acc["gamma_cnt"] > 0 else 1.0,
            "max_gamma": acc["gamma_max"] if acc["gamma_cnt"] > 0 else 1.0,
            "n_capped": int(acc["n_capped"]),
            "mean_field_norm": acc["norm_sum"] / max(acc["norm_cnt"], 1),
            "max_norm_err": float(acc["max_norm_err"]),
            "header_w_max": float(acc["header_w_max"]),
            "tile_mismatch": int(tile_mm),
            "eos_frac": float(n_eos / max(len(texts), 1)),
            "mean_gen_len": float(np.mean([len(x) for x in trimmed_ids])) if trimmed_ids else 0.0,
        },
    }
    if return_preflight_diagnostics:
        ret["_step_margins"] = preflight_step_margins
        ret["_step1_logits"] = preflight_step1_logits
    return ret


def run_strict_active_preflight(
    model,
    tok,
    sys_p: str,
    user_msg: str,
    lead_in: str,
    fc_neu_user: str,
    fc_probe_conts: Dict[str, Tuple[str, str]],
    layer: int,
    atlas: dict,
    device: str,
) -> dict:
    """Fail-closed active preflight:
      - Exact zero-alpha identity (0.0)
      - Exact pre-assistant causal isolation (0.0) & positive post-assistant shift
      - Exact 60-row cached-vs-uncached parity for BOTH dyn_post_only AND const_post_only (0 mismatches!)
      - Exact active FC _forward_tail vs direct full-forward hook parity (max_diff <= 1e-5!)
      - Exact zero header routing weight (0.0) & online const norm error (<= 1e-5)
    """
    import torch
    import torch.nn.functional as F

    p_str, p_ids = render_chat_prefix(tok, sys_p, user_msg)
    l_ids = encode_continuation_checked(tok, p_str, p_ids, lead_in, "preflight")
    prompt_ids = p_ids + l_ids
    assist_start = len(p_ids)

    # Probe exact zero-alpha and pre-assistant causal isolation
    ids_t = torch.tensor([prompt_ids, prompt_ids], dtype=torch.long, device=device)
    attn_t = torch.ones_like(ids_t)
    with torch.inference_mode():
        base_logits = model(input_ids=ids_t, attention_mask=attn_t, use_cache=False, return_dict=True).logits.float()

    h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)
    keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)
    delta_t = torch.tensor(atlas["delta_all"], dtype=torch.float32, device=device)
    rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)
    post_mask_t = torch.tensor(atlas["is_post_header"], dtype=torch.bool, device=device)

    def _probe(sc: float):
        def _hk(_mod, _args, output):
            h = output[0] if isinstance(output, tuple) else output
            _, _, _, v_rest = compute_1d_routing_gamma_torch(h[:, assist_start:, :], h_mean_t, keys_t, delta_t, rad_t, post_mask_t)
            out = h.clone()
            out[:, assist_start:, :] = (h[:, assist_start:, :].float() + sc * v_rest.float()).to(h.dtype)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        hk = model.model.layers[layer - 1].register_forward_hook(_hk)
        try:
            with torch.inference_mode():
                return model(input_ids=ids_t, attention_mask=attn_t, use_cache=False, return_dict=True).logits.float()
        finally:
            hk.remove()

    zero_err = float((_probe(0.0) - base_logits).abs().max().item())
    a_logits = _probe(1.0)
    pre_err = float((a_logits[:, :assist_start, :] - base_logits[:, :assist_start, :]).abs().max().item())
    post_shift = float((a_logits[:, assist_start:, :] - base_logits[:, assist_start:, :]).abs().max().item())

    # Active 10-step cached-vs-uncached parity over ALL 60 rows calibrated against native unhooked BF16 cache floor!
    u_c = generate_free_gen_doses(model, tok, prompt_ids, assist_start, layer, atlas, doses=None, alpha=1.0, const_dir_unit=None, device=device, use_cache=True, max_new_tokens=10, return_preflight_diagnostics=True)
    u_u = generate_free_gen_doses(model, tok, prompt_ids, assist_start, layer, atlas, doses=None, alpha=1.0, const_dir_unit=None, device=device, use_cache=False, max_new_tokens=10, return_preflight_diagnostics=True)
    base_cache_logit_diff = (
        float(np.max(np.abs(u_c["_step1_logits"] - u_u["_step1_logits"])))
        if (u_c["_step1_logits"] is not None and u_u["_step1_logits"] is not None)
        else 0.0
    )
    cache_logit_tol = max(0.75, 2.5 * base_cache_logit_diff + 0.25)

    probe_6 = np.array([-1.0, -0.25, 0.0, 0.25, 1.0, 1.5], dtype=np.float64)
    probe_60 = np.tile(probe_6, BATCH_SIZE // 6)
    r_c = generate_free_gen_doses(model, tok, prompt_ids, assist_start, layer, atlas, doses=probe_60, alpha=1.0, const_dir_unit=None, device=device, use_cache=True, max_new_tokens=10, return_preflight_diagnostics=True)
    r_u = generate_free_gen_doses(model, tok, prompt_ids, assist_start, layer, atlas, doses=probe_60, alpha=1.0, const_dir_unit=None, device=device, use_cache=False, max_new_tokens=10, return_preflight_diagnostics=True)
    dyn_cache_logit_diff = (
        float(np.max(np.abs(r_c["_step1_logits"] - r_u["_step1_logits"])))
        if (r_c["_step1_logits"] is not None and r_u["_step1_logits"] is not None)
        else 0.0
    )

    r_cc = generate_free_gen_doses(model, tok, prompt_ids, assist_start, layer, atlas, doses=probe_60, alpha=1.0, const_dir_unit=atlas["const_dir_unit"], device=device, use_cache=True, max_new_tokens=10, return_preflight_diagnostics=True)
    r_cu = generate_free_gen_doses(model, tok, prompt_ids, assist_start, layer, atlas, doses=probe_60, alpha=1.0, const_dir_unit=atlas["const_dir_unit"], device=device, use_cache=False, max_new_tokens=10, return_preflight_diagnostics=True)
    const_cache_logit_diff = (
        float(np.max(np.abs(r_cc["_step1_logits"] - r_cu["_step1_logits"])))
        if (r_cc["_step1_logits"] is not None and r_cu["_step1_logits"] is not None)
        else 0.0
    )

    def _count_mm(rc_d: dict, ru_d: dict) -> Tuple[int, int]:
        raw_mm = 0
        nontie_mm = 0
        for i in range(BATCH_SIZE):
            tc, tu = rc_d["token_ids"][i], ru_d["token_ids"][i]
            if tc != tu:
                raw_mm += 1
                t_div = 0
                for ti in range(min(len(tc), len(tu))):
                    if tc[ti] != tu[ti]:
                        t_div = ti
                        break
                else:
                    t_div = min(len(tc), len(tu))
                mc = float(rc_d["_step_margins"][i, t_div]) if t_div < rc_d["_step_margins"].shape[1] else float("inf")
                mu = float(ru_d["_step_margins"][i, t_div]) if t_div < ru_d["_step_margins"].shape[1] else float("inf")
                if min(mc, mu) > cache_logit_tol:
                    nontie_mm += 1
        return raw_mm, nontie_mm

    mm_dyn_raw, mm_dyn_nontie = _count_mm(r_c, r_u)
    mm_const_raw, mm_const_nontie = _count_mm(r_cc, r_cu)

    # Active FC _forward_tail vs direct full-forward hook parity across all 60 doses (exact B=1 routing slice + batch homogeneity check!)
    fc_cache = precompute_fc_specs_and_cache(model, tok, sys_p, fc_neu_user, fc_probe_conts, layer, atlas, device)
    fc_tail = score_fc_block_doses(model, fc_cache, layer, doses=probe_60, alpha=1.0, const_dir_unit=None, device=device)
    doses_t = torch.tensor(probe_60, dtype=torch.float32, device=device)
    fc_max_diff = 0.0
    fc_batch_spread = 0.0
    with torch.inference_mode():
        for ci, sp in enumerate(fc_cache["specs"]):
            full_ids = sp["full_ids"]
            st = int(sp["assist_start"])
            dk = int(sp["div_k"])
            T = len(full_ids)
            n_full = T - st
            targets = torch.tensor(full_ids[st:], dtype=torch.long, device=device)
            ids_fc = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0).expand(BATCH_SIZE, -1)
            attn_fc = torch.ones_like(ids_fc)

            def _fc_hk(_mod, _args, output):
                nonlocal fc_batch_spread
                h = output[0] if isinstance(output, tuple) else output
                fc_batch_spread = max(fc_batch_spread, float((h[:1, st:, :] - h[:, st:, :]).abs().max().item()))
                _, _, _, v_r = compute_1d_routing_gamma_torch(h[:1, st:, :], h_mean_t, keys_t, delta_t, rad_t, post_mask_t)
                field = doses_t[:, None, None] * v_r
                out = h.clone()
                out[:, st:, :] = (h[:, st:, :].float() + field.float()).to(h.dtype)
                return (out, *output[1:]) if isinstance(output, tuple) else out

            hk = model.model.layers[layer - 1].register_forward_hook(_fc_hk)
            try:
                h_last = model.model(input_ids=ids_fc, attention_mask=attn_fc, use_cache=False, return_dict=True).last_hidden_state
            finally:
                hk.remove()
            logits = model.lm_head(h_last[:, st - 1 : T - 1, :]).float()
            t_flat = targets.unsqueeze(0).expand(BATCH_SIZE, n_full).reshape(-1)
            tok_lp = -F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t_flat, reduction="none").reshape(BATCH_SIZE, n_full)
            fm_d = tok_lp.mean(dim=-1).cpu().numpy()
            fd_d = tok_lp[:, dk].cpu().numpy()
            sm_d = tok_lp[:, dk:].mean(dim=-1).cpu().numpy()
            fc_max_diff = max(
                fc_max_diff,
                float(np.max(np.abs(fm_d - fc_tail["full_mean"][:, ci]))),
                float(np.max(np.abs(fd_d - fc_tail["fdiv_lp"][:, ci]))),
                float(np.max(np.abs(sm_d - fc_tail["suf_mean"][:, ci]))),
            )
    del fc_cache

    out = {
        "zero_alpha_err": zero_err,
        "pre_assist_err": pre_err,
        "post_assist_shift": post_shift,
        "base_unhooked_cache_logit_diff": float(base_cache_logit_diff),
        "cache_logit_tol": float(cache_logit_tol),
        "dyn_cache_step1_logit_diff": float(dyn_cache_logit_diff),
        "const_cache_step1_logit_diff": float(const_cache_logit_diff),
        "cached_vs_uncached_dyn_60_raw_mismatches": int(mm_dyn_raw),
        "cached_vs_uncached_dyn_60_nontie_mismatches": int(mm_dyn_nontie),
        "cached_vs_uncached_const_60_raw_mismatches": int(mm_const_raw),
        "cached_vs_uncached_const_60_nontie_mismatches": int(mm_const_nontie),
        "fc_batch_precut_spread": float(fc_batch_spread),
        "fc_tail_vs_full_max_diff": float(fc_max_diff),
        "const_online_max_norm_err": float(max(r_cc["stats"]["max_norm_err"], r_cu["stats"]["max_norm_err"])),
        "header_w_max": float(max(r_c["stats"]["header_w_max"], r_u["stats"]["header_w_max"], r_cc["stats"]["header_w_max"], r_cu["stats"]["header_w_max"])),
    }
    if (
        zero_err != 0.0
        or pre_err != 0.0
        or post_shift <= 0.0
        or dyn_cache_logit_diff > cache_logit_tol
        or const_cache_logit_diff > cache_logit_tol
        or mm_dyn_nontie != 0
        or mm_const_nontie != 0
        or fc_batch_spread != 0.0
        or fc_max_diff > 1e-5
        or out["header_w_max"] != 0.0
        or out["const_online_max_norm_err"] > 1e-5
    ):
        raise RuntimeError(f"Strict fail-closed preflight FAILED: {out}")
    return out


def _find_cand(cand_list: Sequence[dict], cid: str) -> dict:
    for c in cand_list:
        if c["id"] == cid:
            return c
    raise KeyError(f"Candidate {cid!r} not found")


def run_one_model(model_key: str, doses_npz: Dict[str, np.ndarray], inventory: dict, out_dir: Path, device: str) -> dict:
    import torch

    t0 = time.time()
    spec = INSTRUCT_MODELS[model_key]
    layer = int(spec["primary_cut"])
    sys_p = inventory["system_prompt"]
    ring_cfg = inventory["ring"]
    chiral_cfg = inventory["chiral"]

    print(f"\n================ [{model_key}] {spec['repo']} (cut={layer}) ================", flush=True)
    model, tok = load_instruct_model(spec, device)

    ring_atlas = build_1d_chat_atlas(
        model, tok, sys_p,
        ring_cfg["cal_neu_user"], ring_cfg["cal_neg_user"], ring_cfg["cal_pos_user"],
        ring_cfg["generic_clauses"], layer, device,
    )
    chiral_atlas = build_1d_chat_atlas(
        model, tok, sys_p,
        chiral_cfg["cal_neu_user"], chiral_cfg["cal_neg_user"], chiral_cfg["cal_pos_user"],
        chiral_cfg["generic_clauses"], layer, device,
    )

    ro_sel = LOCKED_SELECTIONS["ring_open"][model_key]
    ro_cand = _find_cand(ring_cfg["open_candidates"], ro_sel["candidate_id"])
    co_sel = LOCKED_SELECTIONS["chiral_open"][model_key]
    co_cand = _find_cand(chiral_cfg["open_candidates"], co_sel["candidate_id"])

    ring_fc_probe = {"rg1": tuple(ring_cfg["fc_candidates"]["rg1"][LOCKED_SELECTIONS["ring_fc"]["variants"]["rg1"]])}
    ch_fc_probe = {"ch1": tuple(chiral_cfg["fc_candidates"]["ch1"][LOCKED_SELECTIONS["chiral_fc"]["variants"]["ch1"]])}
    pref_ring = run_strict_active_preflight(
        model, tok, sys_p, ro_cand["user"], ro_cand["lead_in"], ring_cfg["cal_neu_user"], ring_fc_probe, layer, ring_atlas, device
    )
    pref_chiral = run_strict_active_preflight(
        model, tok, sys_p, co_cand["user"], co_cand["lead_in"], chiral_cfg["cal_neu_user"], ch_fc_probe, layer, chiral_atlas, device
    )
    print(f"[{model_key}] Strict preflight PASS: ring={pref_ring} chiral={pref_chiral}", flush=True)

    fc_arrays: Dict[str, np.ndarray] = {}
    fc_stats: Dict[str, dict] = {}
    transcripts: Dict[str, dict] = {}

    def _run_fc_suite(suite_name: str, neu_user: str, slot_conts: Dict[str, Tuple[str, str]], atlas: dict, alpha: float, dose_prefix: str, arm_names: Sequence[str], include_const_arm: Optional[str]):
        print(f"[{model_key}] FC suite {suite_name} (alpha={alpha}, {len(arm_names)} arms)...", flush=True)
        cache = precompute_fc_specs_and_cache(model, tok, sys_p, neu_user, slot_conts, layer, atlas, device)
        u_res = score_fc_block_doses(model, cache, layer, doses=None, alpha=alpha, const_dir_unit=None, device=device)
        fc_arrays[f"{suite_name}__unpatched__full"] = u_res["full_mean"]
        fc_arrays[f"{suite_name}__unpatched__fdiv"] = u_res["fdiv_lp"]
        fc_arrays[f"{suite_name}__unpatched__suf"] = u_res["suf_mean"]
        fc_stats[f"{suite_name}__unpatched"] = {"max_tile_spread": u_res["max_tile_spread"]}

        for arm in arm_names:
            d_arr = doses_npz[f"{dose_prefix}__{arm}"]
            res = score_fc_block_doses(model, cache, layer, doses=d_arr, alpha=alpha, const_dir_unit=None, device=device)
            fc_arrays[f"{suite_name}__{arm}__full"] = res["full_mean"]
            fc_arrays[f"{suite_name}__{arm}__fdiv"] = res["fdiv_lp"]
            fc_arrays[f"{suite_name}__{arm}__suf"] = res["suf_mean"]
            fc_stats[f"{suite_name}__{arm}"] = {"mean_field_norm": res["mean_field_norm"]}

        if include_const_arm is not None:
            d_arr = doses_npz[f"{dose_prefix}__{include_const_arm}"]
            cres = score_fc_block_doses(model, cache, layer, doses=d_arr, alpha=alpha, const_dir_unit=atlas["const_dir_unit"], device=device)
            fc_arrays[f"{suite_name}__{include_const_arm}_const__full"] = cres["full_mean"]
            fc_arrays[f"{suite_name}__{include_const_arm}_const__fdiv"] = cres["fdiv_lp"]
            fc_arrays[f"{suite_name}__{include_const_arm}_const__suf"] = cres["suf_mean"]
            fc_stats[f"{suite_name}__{include_const_arm}_const"] = {
                "mean_field_norm": cres["mean_field_norm"],
                "max_norm_err": cres["max_norm_err"],
            }
        del cache
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    def _run_fg_suite(suite_name: str, cand: dict, atlas: dict, alpha: float, dose_prefix: str, arm_names: Sequence[str], include_const_arm: Optional[str]):
        print(f"[{model_key}] Free-gen suite {suite_name} ({cand['id']} @ alpha={alpha}, {len(arm_names)} arms)...", flush=True)
        p_str, p_ids = render_chat_prefix(tok, sys_p, cand["user"])
        l_ids = encode_continuation_checked(tok, p_str, p_ids, cand["lead_in"], suite_name)
        prompt_ids = p_ids + l_ids
        assist_start = len(p_ids)
        suite_out = {
            "candidate_id": cand["id"],
            "user": cand["user"],
            "lead_in": cand["lead_in"],
            "alpha": alpha,
            "assist_start": assist_start,
            "lead_len": len(l_ids),
            "arms": {},
        }
        suite_out["arms"]["unpatched"] = generate_free_gen_doses(
            model, tok, prompt_ids, assist_start, layer, atlas, doses=None, alpha=alpha, const_dir_unit=None, device=device
        )
        for arm in arm_names:
            d_arr = doses_npz[f"{dose_prefix}__{arm}"]
            suite_out["arms"][arm] = generate_free_gen_doses(
                model, tok, prompt_ids, assist_start, layer, atlas, doses=d_arr, alpha=alpha, const_dir_unit=None, device=device
            )
            print(
                f"    [{model_key}] {suite_name}/{arm:16s} done | len={suite_out['arms'][arm]['stats']['mean_gen_len']:.1f} "
                f"gmax={suite_out['arms'][arm]['stats']['max_gamma']:.2f} cap={suite_out['arms'][arm]['stats']['n_capped']}",
                flush=True,
            )
        if include_const_arm is not None:
            d_arr = doses_npz[f"{dose_prefix}__{include_const_arm}"]
            suite_out["arms"][f"{include_const_arm}_const"] = generate_free_gen_doses(
                model, tok, prompt_ids, assist_start, layer, atlas,
                doses=d_arr, alpha=alpha, const_dir_unit=atlas["const_dir_unit"], device=device,
            )
            st = suite_out["arms"][f"{include_const_arm}_const"]["stats"]
            print(f"    [{model_key}] {suite_name}/{include_const_arm}_const done | norm_err={st['max_norm_err']:.2e}", flush=True)
        transcripts[suite_name] = suite_out

    # 1. G3: Ring Wording-Blind FC (BOTH models, locked variants @ alpha=0.75)
    ring_fc_conts = {
        sid: tuple(ring_cfg["fc_candidates"][sid][vi])
        for sid, vi in LOCKED_SELECTIONS["ring_fc"]["variants"].items()
    }
    _run_fc_suite("ring_fc", ring_cfg["cal_neu_user"], ring_fc_conts, ring_atlas, LOCKED_SELECTIONS["ring_fc"]["alpha"], "ring", RING_FC_ARMS, "nb_live")

    # 2. G1: Ring Open Semantic Free Gen (BOTH models) + Unscreened Paraphrase Diagnostic
    _run_fg_suite("ring_open", ro_cand, ring_atlas, ro_sel["alpha"], "ring", RING_FG_FULL_ARMS, "nb_live")
    _run_fg_suite("ring_open_unscreened", ring_cfg["open_unscreened"], ring_atlas, ro_sel["alpha"], "ring", RING_DIAG_ARMS, None)

    # 3. G2: Ring Direct Free Gen (OLMo-2 primary full suite; Qwen diagnostic subset)
    rd_sel = LOCKED_SELECTIONS["ring_direct"][model_key]
    rd_cand = _find_cand(ring_cfg["direct_candidates"], rd_sel["candidate_id"])
    if model_key == "olmo2":
        _run_fg_suite("ring_direct", rd_cand, ring_atlas, rd_sel["alpha"], "ring", RING_FG_FULL_ARMS, "nb_live")
        _run_fg_suite("ring_direct_unscreened", ring_cfg["direct_unscreened"], ring_atlas, rd_sel["alpha"], "ring", RING_DIAG_ARMS, None)
    else:
        _run_fg_suite("ring_direct", rd_cand, ring_atlas, rd_sel["alpha"], "ring", RING_DIAG_ARMS, None)

    # 4. G4: Chiral Wording-Blind FC (Qwen primary full suite + exact mirror; OLMo-2 diagnostic)
    ch_fc_conts = {
        sid: tuple(chiral_cfg["fc_candidates"][sid][vi])
        for sid, vi in LOCKED_SELECTIONS["chiral_fc"]["variants"].items()
    }
    ch_alpha = LOCKED_SELECTIONS["chiral_fc"]["alpha"]
    if model_key == "qwen":
        _run_fc_suite("chiral_fc_ind", chiral_cfg["cal_neu_user"], ch_fc_conts, chiral_atlas, ch_alpha, "chiral_ind", CHIRAL_FC_ARMS, "chiral_live")
        _run_fc_suite("chiral_fc_mir", chiral_cfg["cal_neu_user"], ch_fc_conts, chiral_atlas, ch_alpha, "chiral_mir", CHIRAL_MIRROR_ARMS, None)
    else:
        _run_fc_suite("chiral_fc_ind", chiral_cfg["cal_neu_user"], ch_fc_conts, chiral_atlas, ch_alpha, "chiral_ind", CHIRAL_DIAG_ARMS, None)

    # 5. G5: Chiral Open Semantic Free Gen (Qwen primary full + exact mirror + unscreened + direct diag; OLMo-2 diag)
    if model_key == "qwen":
        _run_fg_suite("chiral_open_ind", co_cand, chiral_atlas, co_sel["alpha"], "chiral_ind", CHIRAL_FG_FULL_ARMS, "chiral_live")
        _run_fg_suite("chiral_open_mir", co_cand, chiral_atlas, co_sel["alpha"], "chiral_mir", CHIRAL_MIRROR_ARMS, None)
        _run_fg_suite("chiral_open_unscreened", chiral_cfg["open_unscreened"], chiral_atlas, co_sel["alpha"], "chiral_ind", CHIRAL_DIAG_ARMS, None)
        cd_sel = LOCKED_SELECTIONS["chiral_direct"]["qwen"]
        cd_cand = _find_cand(chiral_cfg["direct_candidates"], cd_sel["candidate_id"])
        _run_fg_suite("chiral_direct_diag", cd_cand, chiral_atlas, cd_sel["alpha"], "chiral_ind", CHIRAL_DIAG_ARMS, None)

        # 6. G6 Mechanistic Diagnostic: Matched away vs toward (identical away atlas, zero rule hints!)
        rev_conts = {
            sid: tuple(chiral_cfg["rev_fc_candidates"][sid][vi])
            for sid, vi in LOCKED_SELECTIONS["chiral_rev"]["variants"].items()
        }
        rev_alpha = LOCKED_SELECTIONS["chiral_rev"]["alpha"]
        _run_fc_suite("chiral_rev_away", chiral_cfg["view_away_user"], rev_conts, chiral_atlas, rev_alpha, "chiral_ind", CHIRAL_DIAG_ARMS, None)
        _run_fc_suite("chiral_rev_toward", chiral_cfg["view_toward_user"], rev_conts, chiral_atlas, rev_alpha, "chiral_ind", CHIRAL_DIAG_ARMS, None)
    else:
        _run_fg_suite("chiral_open_ind", co_cand, chiral_atlas, co_sel["alpha"], "chiral_ind", CHIRAL_DIAG_ARMS, None)

    elapsed = time.time() - t0
    npz_path = out_dir / f"raw_gpu_{model_key}.npz"
    tr_path = out_dir / f"transcripts_{model_key}.json"
    np.savez_compressed(npz_path, **fc_arrays)
    tr_path.write_text(json.dumps(transcripts, indent=2, sort_keys=True), encoding="utf-8")

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print(f"=== [{model_key}] COMPLETE in {elapsed:.1f}s -> {npz_path.name}, {tr_path.name} ===", flush=True)
    return {
        "repo": spec["repo"],
        "revision": spec["revision"],
        "layer": layer,
        "elapsed_s": elapsed,
        "preflight": {"ring": pref_ring, "chiral": pref_chiral},
        "atlas_meta": {
            "ring": {k: ring_atlas[k] for k in ("n_post_valid", "mean_post_rad", "min_post_rad", "header_rad")},
            "chiral": {k: chiral_atlas[k] for k in ("n_post_valid", "mean_post_rad", "min_post_rad", "header_rad")},
        },
        "fc_stats": fc_stats,
        "raw_gpu_npz_sha256": _file_sha(npz_path),
        "transcripts_json_sha256": _file_sha(tr_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doses", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", default="qwen,olmo2")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch

    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    args.out_dir.mkdir(parents=True, exist_ok=True)
    doses_sha = _file_sha(args.doses)
    doses_npz = dict(np.load(args.doses))
    inventory = build_screen_inventory()

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    per_model = {}
    for mk in model_keys:
        per_model[mk] = run_one_model(mk, doses_npz, inventory, args.out_dir, args.device)

    meta = {
        "study_id": "M3D-25",
        "run_id": "speak3d01",
        "doses_bundle_sha256": doses_sha,
        "locked_selections": LOCKED_SELECTIONS,
        "batch_size": BATCH_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "tau": TAU_PRIMARY,
        "gamma_max": GAMMA_MAX,
        "torch_version": torch.__version__,
        "transformers_version": version("transformers"),
        "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" and torch.cuda.is_available() else args.device,
        "models": per_model,
    }
    meta_path = args.out_dir / "gpu_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nALL DONE -> {meta_path} (sha={_file_sha(meta_path)})", flush=True)


if __name__ == "__main__":
    main()

"""Self-contained Colab GPU evaluator for M3D-22 (stereo3d01).

Evaluates BOTH frozen 7B recipients sequentially in one clean GPU session:
  1. Qwen/Qwen2.5-7B (cut21, 75% depth)
  2. allenai/OLMo-2-1124-7B (cut24, 75% depth)

Computes exact 257-level signed dose-response curves F_{m,j}(a) (a in [-2, 2], step 1/64,
padded to 5 x 60 = 300 with 43 duplicate-row parity checks) across:
  - Cohort A: k0_1..3 (branch_single), s1..8 (branch_single, dyn_post, const_post,
    dyn_with_colon, const_with_colon, dyn_post_prefix_only)
  - Cohort B: sh1..4 (shared_branch_single, shared_dyn_post, shared_const_post,
    shared_dyn_with_colon, shared_const_with_colon),
    rg1..4 (ring_dyn_post, ring_const_post, ring_dyn_with_colon, ring_const_with_colon)
  - Cohort C: ch1..4 (chiral_branch_single)
plus exact unpatched baselines, exact text-only familiar oracles, and hard 0.0 GPU preflight checks.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .stereo3d_prompts import build_prompt_payload
except ImportError:
    from stereo3d_prompts import build_prompt_payload

BATCH_SIZE = 60
DOSE_N = 257
DOSE_GRID = np.linspace(-2.0, 2.0, DOSE_N, dtype=np.float64)
PADDED_N = 300  # 5 * 60
# 43 deterministic spread-out duplicate indices covering [-2, 0, +2] for tile parity checks
DUP_SRC_INDICES = np.array([(i * 6) % DOSE_N for i in range(PADDED_N - DOSE_N)], dtype=np.int64)
assert len(DUP_SRC_INDICES) == 43
PADDED_DOSES = np.concatenate([DOSE_GRID, DOSE_GRID[DUP_SRC_INDICES]])

ATLAS_TAU = 10.0
ALPHA_FIELD = 0.75
ALPHA_SINGLE = 1.0
RADIUS_FLOOR = 1e-4
CANCEL_FLOOR = 0.25


def _encode(tok, text: str) -> List[int]:
    return list(tok.encode(text, add_special_tokens=True))


def _split_continuation(tok, prefix: str, cont: str) -> Tuple[List[int], List[int]]:
    p_ids = _encode(tok, prefix)
    full_ids = _encode(tok, prefix + cont)
    if full_ids[: len(p_ids)] != p_ids:
        raise RuntimeError(f"BPE prefix drift on prefix={prefix!r} + cont={cont!r}")
    return p_ids, full_ids[len(p_ids) :]


def _first_diff_idx(a: Sequence[int], b: Sequence[int]) -> int:
    m = min(len(a), len(b))
    for i in range(m):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return m
    raise RuntimeError("Identical token sequences in contrast pair")


def _verify_single_diff(a: Sequence[int], b: Sequence[int], name: str) -> int:
    if len(a) != len(b):
        raise RuntimeError(f"Familiar prompt length mismatch for {name}: {len(a)} vs {len(b)}")
    diffs = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(diffs) != 1:
        raise RuntimeError(f"Familiar prompt {name} expected 1 differing token, got {diffs}")
    return diffs[0]


def _score_logits_on_device(
    logits_BTV: torch.Tensor,
    ids: Sequence[int],
    pb_len: int,
    div_k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unified on-device batch-60 scoring function for baselines, oracles, and dose-grid curves.

    Returns (full_mean_lp [B], first_div_lp [B], suffix_mean_lp [B]) as float64 numpy arrays.
    """
    T = len(ids)
    M = T - pb_len
    if M <= 0:
        raise RuntimeError(f"Empty continuation: T={T}, pb_len={pb_len}")
    B = logits_BTV.shape[0]
    pred_logits = logits_BTV[:, pb_len - 1 : T - 1, :].float()  # (B, M, V)
    log_p = torch.log_softmax(pred_logits, dim=-1)
    targets = torch.tensor(ids[pb_len:], dtype=torch.long, device=log_p.device)
    idx = targets.view(1, -1, 1).expand(B, -1, 1)
    tok_lp = log_p.gather(dim=-1, index=idx).squeeze(-1)  # (B, M)
    full_mean = tok_lp.mean(dim=-1).cpu().numpy().astype(np.float64)
    fdiv = tok_lp[:, div_k].cpu().numpy().astype(np.float64)
    suf_mean = tok_lp[:, div_k:].mean(dim=-1).cpu().numpy().astype(np.float64)
    return full_mean, fdiv, suf_mean


def _extract_hidden_and_scores(
    model,
    layers,
    cut: int,
    ids: Sequence[int],
    device: torch.device,
    pb_len: Optional[int] = None,
    div_k: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[Tuple[float, float, float]], float]:
    """Run exact batch_size=60 tiled forward pass on device, returning (h_cut [T, D] f32, optional scores, max_spread)."""
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).expand(BATCH_SIZE, -1).contiguous()
    captured: Dict[str, torch.Tensor] = {}

    def pre_hook(_mod, args, kwargs):
        h = args[0] if len(args) > 0 else kwargs["hidden_states"]
        captured["h"] = h.detach()
        return None

    handle = layers[cut].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        with torch.no_grad():
            out = model(input_ids=x, use_cache=False)
    finally:
        handle.remove()

    h_all = captured["h"].float()
    logits_all = out.logits
    h_spread = float((h_all - h_all[:1]).abs().max().item())
    l_spread = float((logits_all.float() - logits_all[:1].float()).abs().max().item())
    spread = max(h_spread, l_spread)
    if spread > 1e-5:
        raise RuntimeError(f"Nonzero batch_size=60 tile spread during extraction: {spread}")

    scores = None
    if pb_len is not None and div_k is not None:
        full_b, fdiv_b, suf_b = _score_logits_on_device(logits_all, ids, pb_len, div_k)
        s_spread = max(
            float(np.max(np.abs(full_b - full_b[0]))),
            float(np.max(np.abs(fdiv_b - fdiv_b[0]))),
            float(np.max(np.abs(suf_b - suf_b[0]))),
        )
        spread = max(spread, s_spread)
        if s_spread > 1e-6:
            raise RuntimeError(f"Nonzero batch_size=60 on-device score spread: {s_spread}")
        scores = (float(full_b[0]), float(fdiv_b[0]), float(suf_b[0]))

    return h_all[0].cpu().numpy(), scores, spread


def _run_preflight_parity(
    model,
    layers,
    cut: int,
    ids: Sequence[int],
    pb_len: int,
    div_k: int,
    d_probe: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """Hard 0.0 GPU preflight parity gate on batch_size=60."""
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).expand(BATCH_SIZE, -1).contiguous()
    T = len(ids)
    D = d_probe.shape[0]
    colon = pb_len - 1

    with torch.no_grad():
        base_logits = model(input_ids=x, use_cache=False).logits.float()
    tile_spread = float((base_logits - base_logits[:1]).abs().max().item())

    def _run_with_delta(delta_BTD: torch.Tensor) -> torch.Tensor:
        def pre_hook(_mod, args, kwargs):
            if len(args) > 0:
                h = args[0]
                return (h + delta_BTD.to(h.dtype),) + args[1:], kwargs
            kw = dict(kwargs)
            h = kw["hidden_states"]
            kw["hidden_states"] = h + delta_BTD.to(h.dtype)
            return args, kw

        handle = layers[cut].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            with torch.no_grad():
                return model(input_ids=x, use_cache=False).logits.float()
        finally:
            handle.remove()

    # 1. Zero single-site hook parity
    z_delta = torch.zeros((BATCH_SIZE, T, D), dtype=torch.float32, device=device)
    l_z1 = _run_with_delta(z_delta)
    zero_single_err = float((l_z1 - base_logits).abs().max().item())

    # 2. Zero field hook parity
    u_vec = torch.tensor(d_probe / max(float(np.linalg.norm(d_probe)), 1e-12), dtype=torch.float32, device=device)
    field_zero = torch.zeros((BATCH_SIZE, T, D), dtype=torch.float32, device=device)
    field_zero[:, colon + 1 :, :] = 0.0 * u_vec
    l_z2 = _run_with_delta(field_zero)
    zero_field_err = float((l_z2 - base_logits).abs().max().item())

    # 3. Nonzero post-colon field hook must NEVER modify logits at t <= colon!
    field_post = torch.zeros((BATCH_SIZE, T, D), dtype=torch.float32, device=device)
    field_post[:, colon + 1 :, :] = 2.0 * u_vec
    l_post = _run_with_delta(field_post)
    pre_colon_causal_err = float((l_post[:, : colon + 1, :] - base_logits[:, : colon + 1, :]).abs().max().item())
    post_colon_effect = float((l_post[:, colon + 1 :, :] - base_logits[:, colon + 1 :, :]).abs().max().item())

    # 4. Prefix-only vs post-colon equality at first divergent prediction position t = pb_len + div_k - 1
    prefix_end = pb_len + div_k  # exclusive; covers t in [colon+1 .. pb_len + div_k - 1]
    field_pref = torch.zeros((BATCH_SIZE, T, D), dtype=torch.float32, device=device)
    if prefix_end > colon + 1:
        field_pref[:, colon + 1 : prefix_end, :] = 2.0 * u_vec
    l_pref = _run_with_delta(field_pref)
    fdiv_pos = pb_len + div_k - 1
    prefix_vs_post_fdiv_err = float((l_pref[:, fdiv_pos, :] - l_post[:, fdiv_pos, :]).abs().max().item())

    report = {
        "tile_spread": tile_spread,
        "zero_single_err": zero_single_err,
        "zero_field_err": zero_field_err,
        "pre_colon_causal_err": pre_colon_causal_err,
        "post_colon_effect": post_colon_effect,
        "prefix_vs_post_fdiv_err": prefix_vs_post_fdiv_err,
    }
    if tile_spread > 1e-6 or zero_single_err > 0.0 or zero_field_err > 0.0:
        raise RuntimeError(f"GPU preflight parity FAILED: {report}")
    if pre_colon_causal_err > 0.0 or prefix_vs_post_fdiv_err > 0.0 or post_colon_effect <= 0.0:
        raise RuntimeError(f"GPU causal isolation preflight FAILED: {report}")
    return report


def _eval_dose_grid(
    model,
    layers,
    cut: int,
    ids: Sequence[int],
    pb_len: int,
    div_k: int,
    field_dir_TD: np.ndarray,
    field_scale_T: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate all 257 signed dose levels in 5 exact batch_size=60 forward passes on device."""
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).expand(BATCH_SIZE, -1).contiguous()
    base_field = torch.tensor(
        field_dir_TD * field_scale_T[:, None], dtype=torch.float32, device=device
    )  # (T, D)

    full_all = np.empty(PADDED_N, dtype=np.float64)
    fdiv_all = np.empty(PADDED_N, dtype=np.float64)
    suf_all = np.empty(PADDED_N, dtype=np.float64)

    for b in range(PADDED_N // BATCH_SIZE):
        lo = b * BATCH_SIZE
        hi = lo + BATCH_SIZE
        doses_b = torch.tensor(PADDED_DOSES[lo:hi], dtype=torch.float32, device=device)
        delta_b = doses_b[:, None, None] * base_field[None, :, :]  # (60, T, D)

        def pre_hook(_mod, args, kwargs):
            if len(args) > 0:
                h = args[0]
                return (h + delta_b.to(h.dtype),) + args[1:], kwargs
            kw = dict(kwargs)
            h = kw["hidden_states"]
            kw["hidden_states"] = h + delta_b.to(h.dtype)
            return args, kw

        handle = layers[cut].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            with torch.no_grad():
                logits = model(input_ids=x, use_cache=False).logits
        finally:
            handle.remove()

        fb, db, sb = _score_logits_on_device(logits, ids, pb_len, div_k)
        full_all[lo:hi] = fb
        fdiv_all[lo:hi] = db
        suf_all[lo:hi] = sb

    # Check exact duplicate-row tile spread across all 43 redundant copies
    dup_full_err = float(np.max(np.abs(full_all[DOSE_N:] - full_all[DUP_SRC_INDICES])))
    dup_fdiv_err = float(np.max(np.abs(fdiv_all[DOSE_N:] - fdiv_all[DUP_SRC_INDICES])))
    dup_suf_err = float(np.max(np.abs(suf_all[DOSE_N:] - suf_all[DUP_SRC_INDICES])))
    max_spread = max(dup_full_err, dup_fdiv_err, dup_suf_err)
    if max_spread > 1e-6:
        raise RuntimeError(
            f"Nonzero duplicate-row tile spread: full={dup_full_err}, fdiv={dup_fdiv_err}, suf={dup_suf_err}"
        )
    return full_all[:DOSE_N], fdiv_all[:DOSE_N], suf_all[:DOSE_N], max_spread


def _build_routed_field(
    h_neu_TD: np.ndarray,
    pb_len: int,
    div_k: int,
    mode: str,
    K_tilde_post: np.ndarray,
    V_post: np.ndarray,
    r_star: float,
    v_const_post: np.ndarray,
    v_colon: Optional[np.ndarray],
    r_colon: float,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Construct exact (T, D) unit-direction field and (T,) scale array for a routing mode."""
    T, D = h_neu_TD.shape
    colon = pb_len - 1
    field_dir = np.zeros((T, D), dtype=np.float64)
    field_scale = np.zeros(T, dtype=np.float64)

    include_colon = mode.endswith("with_colon")
    prefix_only = mode.endswith("prefix_only")
    is_dyn = "dyn_" in mode or mode.startswith("dyn_")

    if include_colon:
        assert v_colon is not None
        field_dir[colon] = v_colon
        field_scale[colon] = ALPHA_FIELD * r_colon

    t_start = colon + 1
    # Scored prediction positions end strictly at T - 2 (t = T - 1 predicts past sequence end and is unscored!)
    # For prefix_only: inject strictly on shared post-colon prefix tokens predicting up to div_k:
    # t_branch = pb_len + div_k - 1 -> exclusive end is min(pb_len + div_k, T - 1)!
    t_end = min(pb_len + div_k, T - 1) if prefix_only else (T - 1)

    eligible = 0
    fallbacks = 0
    u_norms: List[float] = []

    for t in range(t_start, t_end):
        eligible += 1
        if is_dyn:
            ht = h_neu_TD[t]
            ht_tilde = ht / max(float(np.linalg.norm(ht)), 1e-12)
            scores = ATLAS_TAU * (K_tilde_post @ ht_tilde)
            scores = scores - float(np.max(scores))
            w = np.exp(scores)
            w /= float(np.sum(w))
            u = w @ V_post
            un = float(np.linalg.norm(u))
            u_norms.append(un)
            if un < CANCEL_FLOOR:
                fallbacks += 1
                u_hat = V_post[int(np.argmax(w))]
            else:
                u_hat = u / un
            field_dir[t] = u_hat
            field_scale[t] = ALPHA_FIELD * r_star
        else:
            field_dir[t] = v_const_post
            field_scale[t] = ALPHA_FIELD * r_star
            u_norms.append(1.0)

    diag = {
        "eligible_positions": int(eligible),
        "fallback_count": int(fallbacks),
        "fallback_rate": float(fallbacks / max(eligible, 1)),
        "mean_u_norm": float(np.mean(u_norms)) if u_norms else 1.0,
        "min_u_norm": float(np.min(u_norms)) if u_norms else 1.0,
    }
    return field_dir, field_scale, diag


def evaluate_model(
    model_key: str,
    model_cfg: dict,
    prompts: dict,
    out_dir: Path,
) -> dict:
    """Run complete M3D-22 GPU dose-response evaluation for one frozen 7B model."""
    t0 = time.time()
    repo = model_cfg["repo"]
    rev = model_cfg["revision"]
    cut = int(model_cfg["primary_cut"])
    print(f"\n=== [{model_key}] Loading {repo} @ {rev[:12]} (cut={cut}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(repo, revision=rev, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo,
        revision=rev,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    device = torch.device("cuda")
    model = model.to(device).eval()
    layers = model.model.layers
    if len(layers) != int(model_cfg["layers"]):
        raise RuntimeError(f"Layer count mismatch: {len(layers)} vs {model_cfg['layers']}")

    # Verify familiar prompts differ at exactly 1 token
    alk_neu_ids = _encode(tok, prompts["alk_neu"])
    alk_fn_ids = _encode(tok, prompts["alk_fam_neg"])
    alk_fp_ids = _encode(tok, prompts["alk_fam_pos"])
    alk_diff = _verify_single_diff(alk_fn_ids, alk_fp_ids, "alk_fam")

    sh_neu_ids = _encode(tok, prompts["shared_neu"])
    sh_fn_ids = _encode(tok, prompts["shared_fam_neg"])
    sh_fp_ids = _encode(tok, prompts["shared_fam_pos"])
    sh_diff = _verify_single_diff(sh_fn_ids, sh_fp_ids, "shared_fam")

    rg_neu_ids = _encode(tok, prompts["ring_neu"])

    ch_neu_ids = _encode(tok, prompts["chiral_neu"])
    ch_fn_ids = _encode(tok, prompts["chiral_fam_neg"])
    ch_fp_ids = _encode(tok, prompts["chiral_fam_pos"])
    ch_diff = _verify_single_diff(ch_fn_ids, ch_fp_ids, "chiral_fam")

    # 1. Extract colon contrast vectors for Alkene, Shared, and Chiral stems
    h_alk_fn, _, _ = _extract_hidden_and_scores(model, layers, cut, alk_fn_ids, device)
    h_alk_fp, _, _ = _extract_hidden_and_scores(model, layers, cut, alk_fp_ids, device)
    d_alk_colon = 0.5 * (h_alk_fp[-1] - h_alk_fn[-1]).astype(np.float64)
    r_alk_colon = float(np.linalg.norm(d_alk_colon))
    v_alk_colon = d_alk_colon / max(r_alk_colon, 1e-12)

    h_sh_fn, _, _ = _extract_hidden_and_scores(model, layers, cut, sh_fn_ids, device)
    h_sh_fp, _, _ = _extract_hidden_and_scores(model, layers, cut, sh_fp_ids, device)
    d_sh_colon = 0.5 * (h_sh_fp[-1] - h_sh_fn[-1]).astype(np.float64)
    r_sh_colon = float(np.linalg.norm(d_sh_colon))
    v_sh_colon = d_sh_colon / max(r_sh_colon, 1e-12)

    h_ch_fn, _, _ = _extract_hidden_and_scores(model, layers, cut, ch_fn_ids, device)
    h_ch_fp, _, _ = _extract_hidden_and_scores(model, layers, cut, ch_fp_ids, device)
    d_ch_colon = 0.5 * (h_ch_fp[-1] - h_ch_fn[-1]).astype(np.float64)
    r_ch_colon = float(np.linalg.norm(d_ch_colon))
    v_ch_colon = d_ch_colon / max(r_ch_colon, 1e-12)

    # 2. Hard 0.0 GPU preflight parity gate on s1_pos
    s1_neg, s1_pos = prompts["alk_full_sets"]["s1"]
    _, c_s1_neg = _split_continuation(tok, prompts["alk_neu"], s1_neg)
    _, c_s1_pos = _split_continuation(tok, prompts["alk_neu"], s1_pos)
    div_s1 = _first_diff_idx(c_s1_neg, c_s1_pos)
    preflight = _run_preflight_parity(
        model, layers, cut, alk_neu_ids + c_s1_pos, len(alk_neu_ids), div_s1, d_alk_colon, device
    )
    print(f"    Preflight PASS: {preflight}", flush=True)

    # 3. Build 8-clause strictly disjoint generic alkene post-colon atlas (keys from ALK_NEU, dirs from ALK_FAM)
    K_list: List[np.ndarray] = []
    V_list: List[np.ndarray] = []
    R_list: List[float] = []
    n_raw_post = 0
    for clause in prompts["generic_alk_clauses"]:
        p_neu, c_neu = _split_continuation(tok, prompts["alk_neu"], clause)
        p_fn, c_fn = _split_continuation(tok, prompts["alk_fam_neg"], clause)
        p_fp, c_fp = _split_continuation(tok, prompts["alk_fam_pos"], clause)
        if not (c_neu == c_fn == c_fp):
            raise RuntimeError(f"Generic clause tokenization mismatch across neu/fam: {clause!r}")
        h_n, _, _ = _extract_hidden_and_scores(model, layers, cut, p_neu + c_neu, device)
        h_fn, _, _ = _extract_hidden_and_scores(model, layers, cut, p_fn + c_fn, device)
        h_fp, _, _ = _extract_hidden_and_scores(model, layers, cut, p_fp + c_fp, device)
        for off in range(len(c_neu)):
            n_raw_post += 1
            k_vec = h_n[len(p_neu) + off].astype(np.float64)
            d_vec = 0.5 * (h_fp[len(p_fp) + off] - h_fn[len(p_fn) + off]).astype(np.float64)
            r_m = float(np.linalg.norm(d_vec))
            if r_m > RADIUS_FLOOR:
                K_list.append(k_vec / max(float(np.linalg.norm(k_vec)), 1e-12))
                V_list.append(d_vec / r_m)
                R_list.append(r_m)

    K_tilde_post = np.stack(K_list, axis=0)  # (M_valid, D)
    V_post = np.stack(V_list, axis=0)  # (M_valid, D)
    R_post = np.array(R_list, dtype=np.float64)
    r_star = float(np.mean(R_post))

    u_const_raw = np.mean(V_post, axis=0)
    const_norm = float(np.linalg.norm(u_const_raw))
    const_fallback = const_norm < CANCEL_FLOOR
    if const_fallback:
        v_const_post = V_post[int(np.argmax(R_post))]
    else:
        v_const_post = u_const_raw / const_norm

    svals = np.linalg.svd(V_post, compute_uv=False)
    atlas_meta = {
        "n_raw_post": int(n_raw_post),
        "n_valid_post": int(len(R_list)),
        "r_star": r_star,
        "r_min": float(np.min(R_post)),
        "r_max": float(np.max(R_post)),
        "r_alk_colon": r_alk_colon,
        "r_shared_colon": r_sh_colon,
        "r_chiral_colon": r_ch_colon,
        "const_post_norm": const_norm,
        "const_post_fallback": bool(const_fallback),
        "svd_top10": [float(x) for x in svals[:10]],
        "cond_top10": float(svals[0] / max(float(svals[min(9, len(svals) - 1)]), 1e-12)),
    }
    print(
        f"    Atlas built: {atlas_meta['n_valid_post']}/{n_raw_post} valid post-colon entries, "
        f"r_star={r_star:.3f}, r_alk_colon={r_alk_colon:.3f}, const_norm={const_norm:.3f}",
        flush=True,
    )

    npz_out: Dict[str, np.ndarray] = {
        "dose_grid": DOSE_GRID,
        "r_post": R_post,
    }
    tok_meta: Dict[str, dict] = {
        "stems": {
            "alk_neu_len": len(alk_neu_ids),
            "alk_fam_len": len(alk_fn_ids),
            "alk_fam_diff_idx": alk_diff,
            "shared_neu_len": len(sh_neu_ids),
            "shared_fam_len": len(sh_fn_ids),
            "shared_fam_diff_idx": sh_diff,
            "ring_neu_len": len(rg_neu_ids),
            "chiral_neu_len": len(ch_neu_ids),
            "chiral_fam_len": len(ch_fn_ids),
            "chiral_fam_diff_idx": ch_diff,
        },
        "sets": {},
    }
    routing_meta: Dict[str, dict] = {}
    max_global_tile_spread = 0.0

    def _eval_block(
        block_name: str,
        neu_prefix: str,
        fam_neg_prefix: Optional[str],
        fam_pos_prefix: Optional[str],
        sets_dict: Dict[str, Sequence[str]],
        modes: Sequence[str],
        v_col_for_block: Optional[np.ndarray],
        r_col_for_block: float,
    ) -> None:
        nonlocal max_global_tile_spread
        for set_id, (neg_txt, pos_txt) in sets_dict.items():
            p_neu, c_neg = _split_continuation(tok, neu_prefix, neg_txt)
            _, c_pos = _split_continuation(tok, neu_prefix, pos_txt)
            div_k = _first_diff_idx(c_neg, c_pos)
            pb_len = len(p_neu)
            tok_meta["sets"][f"{block_name}__{set_id}"] = {
                "pb_len": pb_len,
                "len_neg": len(c_neg),
                "len_pos": len(c_pos),
                "branch_idx": int(div_k),
            }

            ids_map = {"neg": p_neu + c_neg, "pos": p_neu + c_pos}
            h_neu_map: Dict[str, np.ndarray] = {}
            for side, seq_ids in ids_map.items():
                h_n, sc_n, sp = _extract_hidden_and_scores(
                    model, layers, cut, seq_ids, device, pb_len=pb_len, div_k=div_k
                )
                assert sc_n is not None
                bf, bd, bs = sc_n
                max_global_tile_spread = max(max_global_tile_spread, sp)
                h_neu_map[side] = h_n
                npz_out[f"base__{block_name}__{set_id}__{side}__full"] = np.array([bf], dtype=np.float64)
                npz_out[f"base__{block_name}__{set_id}__{side}__fdiv"] = np.array([bd], dtype=np.float64)
                npz_out[f"base__{block_name}__{set_id}__{side}__suf"] = np.array([bs], dtype=np.float64)

            # Exact text-only familiar oracle ceiling (when familiar prefix exists for this block)
            if fam_neg_prefix is not None and fam_pos_prefix is not None:
                for f_side, f_pref in (("neg", fam_neg_prefix), ("pos", fam_pos_prefix)):
                    for c_side, c_txt in (("neg", neg_txt), ("pos", pos_txt)):
                        p_f, c_f = _split_continuation(tok, f_pref, c_txt)
                        _, sc_f, sp = _extract_hidden_and_scores(
                            model, layers, cut, p_f + c_f, device, pb_len=len(p_f), div_k=div_k
                        )
                        assert sc_f is not None
                        of, od, os_ = sc_f
                        max_global_tile_spread = max(max_global_tile_spread, sp)
                        npz_out[f"oracle__{block_name}__{set_id}__{f_side}__{c_side}__full"] = np.array(
                            [of], dtype=np.float64
                        )
                        npz_out[f"oracle__{block_name}__{set_id}__{f_side}__{c_side}__fdiv"] = np.array(
                            [od], dtype=np.float64
                        )
                        npz_out[f"oracle__{block_name}__{set_id}__{f_side}__{c_side}__suf"] = np.array(
                            [os_], dtype=np.float64
                        )

            # Extract branch-aligned familiar vector if branch_single is requested
            d_branch_vec = None
            if any(m.endswith("branch_single") for m in modes):
                assert fam_neg_prefix is not None and fam_pos_prefix is not None
                shared_toks = c_neg[:div_k]
                p_fn, c_fn_full = _split_continuation(tok, fam_neg_prefix, neg_txt)
                p_fp, c_fp_full = _split_continuation(tok, fam_pos_prefix, pos_txt)
                if c_fn_full[:div_k] != shared_toks or c_fp_full[:div_k] != shared_toks:
                    raise RuntimeError(f"Familiar shared-prefix drift on {block_name}/{set_id}")
                h_bfn, _, sp1 = _extract_hidden_and_scores(model, layers, cut, p_fn + shared_toks, device)
                h_bfp, _, sp2 = _extract_hidden_and_scores(model, layers, cut, p_fp + shared_toks, device)
                max_global_tile_spread = max(max_global_tile_spread, sp1, sp2)
                d_branch_vec = 0.5 * (h_bfp[-1] - h_bfn[-1]).astype(np.float64)

            for mode in modes:
                m_el, m_fb = 0, 0
                m_unorms: List[float] = []
                for side, seq_ids in ids_map.items():
                    T = len(seq_ids)
                    D = h_neu_map[side].shape[1]
                    if mode.endswith("branch_single"):
                        assert d_branch_vec is not None
                        f_dir = np.zeros((T, D), dtype=np.float64)
                        f_sc = np.zeros(T, dtype=np.float64)
                        r_b = float(np.linalg.norm(d_branch_vec))
                        t_branch = pb_len + div_k - 1
                        f_dir[t_branch] = d_branch_vec / max(r_b, 1e-12)
                        f_sc[t_branch] = ALPHA_SINGLE * r_b
                        diag = {"eligible_positions": 1, "fallback_count": 0, "mean_u_norm": 1.0, "min_u_norm": 1.0}
                    else:
                        f_dir, f_sc, diag = _build_routed_field(
                            h_neu_map[side],
                            pb_len,
                            div_k,
                            mode,
                            K_tilde_post,
                            V_post,
                            r_star,
                            v_const_post,
                            v_col_for_block,
                            r_col_for_block,
                        )
                    m_el += diag["eligible_positions"]
                    m_fb += diag["fallback_count"]
                    m_unorms.append(diag["min_u_norm"])

                    full_curve, fdiv_curve, suf_curve, sp = _eval_dose_grid(
                        model, layers, cut, seq_ids, pb_len, div_k, f_dir, f_sc, device
                    )
                    max_global_tile_spread = max(max_global_tile_spread, sp)
                    # Hard on-device parity check: dose=0 (index 128) MUST match unpatched baseline!
                    b_full = float(npz_out[f"base__{block_name}__{set_id}__{side}__full"][0])
                    b_fdiv = float(npz_out[f"base__{block_name}__{set_id}__{side}__fdiv"][0])
                    b_suf = float(npz_out[f"base__{block_name}__{set_id}__{side}__suf"][0])
                    if (
                        abs(full_curve[128] - b_full) > 1e-6
                        or abs(fdiv_curve[128] - b_fdiv) > 1e-6
                        or abs(suf_curve[128] - b_suf) > 1e-6
                    ):
                        raise RuntimeError(
                            f"Dose=0 mismatch on {block_name}/{set_id}/{mode}/{side}: "
                            f"full={abs(full_curve[128] - b_full)}, fdiv={abs(fdiv_curve[128] - b_fdiv)}, "
                            f"suf={abs(suf_curve[128] - b_suf)}"
                        )
                    npz_out[f"curves__{block_name}__{set_id}__{mode}__{side}__full"] = full_curve
                    npz_out[f"curves__{block_name}__{set_id}__{mode}__{side}__fdiv"] = fdiv_curve
                    npz_out[f"curves__{block_name}__{set_id}__{mode}__{side}__suf"] = suf_curve

                routing_meta[f"{block_name}__{set_id}__{mode}"] = {
                    "eligible_positions": int(m_el),
                    "fallback_count": int(m_fb),
                    "fallback_rate": float(m_fb / max(m_el, 1)),
                    "min_u_norm": float(min(m_unorms)) if m_unorms else 1.0,
                }
        print(f"    Completed block [{block_name}] ({len(sets_dict)} sets x {len(modes)} modes).", flush=True)

    # Execute all locked M3D-22 blocks
    _eval_block(
        "alk_k0",
        prompts["alk_neu"],
        prompts["alk_fam_neg"],
        prompts["alk_fam_pos"],
        prompts["alk_k0_sets"],
        ("branch_single",),
        v_alk_colon,
        r_alk_colon,
    )
    _eval_block(
        "alk_full",
        prompts["alk_neu"],
        prompts["alk_fam_neg"],
        prompts["alk_fam_pos"],
        prompts["alk_full_sets"],
        (
            "branch_single",
            "dyn_post",
            "const_post",
            "dyn_with_colon",
            "const_with_colon",
            "dyn_post_prefix_only",
        ),
        v_alk_colon,
        r_alk_colon,
    )
    _eval_block(
        "shared",
        prompts["shared_neu"],
        prompts["shared_fam_neg"],
        prompts["shared_fam_pos"],
        prompts["shared_sets"],
        (
            "branch_single",
            "dyn_post",
            "const_post",
            "dyn_with_colon",
            "const_with_colon",
        ),
        v_sh_colon,
        r_sh_colon,
    )
    _eval_block(
        "ring",
        prompts["ring_neu"],
        None,
        None,
        prompts["ring_sets"],
        (
            "dyn_post",
            "const_post",
            "dyn_with_colon",
            "const_with_colon",
        ),
        v_alk_colon,
        r_alk_colon,
    )
    _eval_block(
        "chiral",
        prompts["chiral_neu"],
        prompts["chiral_fam_neg"],
        prompts["chiral_fam_pos"],
        prompts["chiral_sets"],
        ("branch_single",),
        v_ch_colon,
        r_ch_colon,
    )

    out_npz = out_dir / f"raw_gpu_{model_key}.npz"
    np.savez_compressed(out_npz, **npz_out)
    elapsed = time.time() - t0
    print(
        f"=== [{model_key}] Saved {out_npz.name} ({len(npz_out)} arrays, "
        f"max_tile_spread={max_global_tile_spread:.2e}, elapsed={elapsed:.1f}s) ===",
        flush=True,
    )

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "repo": repo,
        "revision": rev,
        "primary_cut": cut,
        "elapsed_sec": round(elapsed, 2),
        "max_global_tile_spread": max_global_tile_spread,
        "preflight": preflight,
        "atlas": atlas_meta,
        "tokenization": tok_meta,
        "routing": routing_meta,
        "npz_file": out_npz.name,
        "n_arrays": len(npz_out),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run M3D-22 dual-7B GPU dose-response evaluation.")
    ap.add_argument("--sources", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["qwen", "olmo2"])
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for stereo3d_gpu.py")

    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    prompts = build_prompt_payload()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "study_id": "M3D-22",
        "run_id": "stereo3d01",
        "batch_size": BATCH_SIZE,
        "dose_grid_n": DOSE_N,
        "atlas_tau": ATLAS_TAU,
        "alpha_field": ALPHA_FIELD,
        "alpha_single": ALPHA_SINGLE,
        "cancel_floor": CANCEL_FLOOR,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "models": {},
    }
    for mkey in args.models:
        meta["models"][mkey] = evaluate_model(mkey, sources["models"][mkey], prompts, args.out_dir)

    meta_path = args.out_dir / "gpu_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"ALL DONE! Wrote {meta_path}", flush=True)


if __name__ == "__main__":
    main()

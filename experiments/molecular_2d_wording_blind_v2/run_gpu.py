"""M2D-L18 GPU runner: Norm-preserving frame transport, 2x2 routing factorial, zero-halogen broader scaffolds, & free generation."""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

SEED = 20261222
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
LAM_DIFF = 0.05       # Exact historical M2D-L13..L17 ridge regularization
DEFAULT_BATCH_SIZE = 60  # Exact divisor of 1,800 (30 tiles), 360 (6 tiles), and 3 (20 oracle copies)
N_SHUFFLE = 4
TAU_PRIMARY = 10.0
ALPHA_PRIMARY = 0.75  # Norm-preserved operating scale matching M2D-L17 ~70-77% empirical sweet spot
GAMMA_MAX = 4.0
MAX_NEW_TOKENS = 20
MAX_TILE_SPREAD_TOL = 1e-6


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_sign_flips(tag: str, n_shuf: int, n_pairs: int) -> list[np.ndarray]:
    seed_int = int.from_bytes(sha256(f"{SEED}:{tag}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed_int)
    return [rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=n_pairs) for _ in range(n_shuf)]


def unit(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    nrm = np.linalg.norm(x64, axis=-1, keepdims=True)
    if np.any(nrm <= 1e-12):
        raise ValueError("Zero-norm vector encountered in unit()")
    return x64 / nrm


def unit_or_zero(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    nrm = np.linalg.norm(x64, axis=-1, keepdims=True)
    return np.where(nrm > 1e-12, x64 / np.maximum(nrm, 1e-12), 0.0)


def pca_plane_3(h_fam3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, list[float]]:
    h64 = np.asarray(h_fam3, dtype=np.float64)
    if h64.shape[0] != 3:
        raise ValueError(f"Expected 3 familiar states, got {h64.shape}")
    mu = h64.mean(axis=0)
    hc = h64 - mu[None, :]
    _, s, vt = np.linalg.svd(hc, full_matrices=False)
    if s[1] <= s[0] * 1e-10:
        raise ValueError(f"Degenerate familiar calibration plane: singular values {s}")
    basis = vt[:2].T  # (D, 2)
    y_f3 = hc @ basis  # (3, 2)
    rad = float(np.linalg.norm(y_f3, axis=1).mean())
    return y_f3, mu, basis, rad, [float(v) for v in s]


def standardize_desc(x_ref: np.ndarray, x_other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xr = np.asarray(x_ref, dtype=np.float64)
    xo = np.asarray(x_other, dtype=np.float64)
    mu = xr.mean(axis=0)
    sd = xr.std(axis=0)
    keep = sd > 1e-12
    return (xr[:, keep] - mu[keep]) / sd[keep], (xo[:, keep] - mu[keep]) / sd[keep]


def fit_pair_diff_direction(
    x_cal_pairs: np.ndarray,
    cal_groups: np.ndarray,
    y_f3: np.ndarray,
    mu_mol: np.ndarray,
    x_query: np.ndarray,
    *,
    lam: float = LAM_DIFF,
    sign_flips: np.ndarray | None = None,
    site_perm: np.ndarray | None = None,
    allow_zero_norm: bool = False,
) -> np.ndarray:
    xp = np.asarray(x_cal_pairs, dtype=np.float64).reshape(len(cal_groups), 2, -1)
    dx = xp[:, 0] - xp[:, 1]
    g = np.asarray(cal_groups, dtype=np.int32)
    a_idx = SITES[g, 0]
    b_idx = SITES[g, 1]
    if site_perm is not None:
        a_idx = site_perm[a_idx]
        b_idx = site_perm[b_idx]
    dy = y_f3[a_idx] - y_f3[b_idx]
    if sign_flips is not None:
        dy = dy * np.asarray(sign_flips, dtype=np.float64)[:, None]

    n, d_x = dx.shape
    cov = (dx.T @ dx) / float(n) + lam * np.eye(d_x, dtype=np.float64)
    rhs = (dx.T @ dy) / float(n)
    M = np.linalg.solve(cov, rhs)
    xq_c = np.asarray(x_query, dtype=np.float64) - mu_mol[None, :]
    raw = xq_c @ M
    return (unit_or_zero if allow_zero_norm else unit)(raw)


def build_panel_mol_views(mol: dict[str, np.ndarray]) -> dict[str, dict]:
    ref_d_h, l8p_d_h = standardize_desc(mol["ref_desc"], mol["l8p_desc"])
    _, q16_d_h = standardize_desc(mol["ref_desc"], mol["q16_desc"])

    ref_d_b, cal_d_b = standardize_desc(mol["broader_ref_desc"], mol["broader_cal_desc"])
    _, test_d_b = standardize_desc(mol["broader_ref_desc"], mol["broader_test_desc"])

    return {
        "l16_fresh": {
            "cal_group": mol["l8p_group"].astype(np.int32),
            "test_group": mol["l16_group"].astype(np.int32),
            "fg_pair_idx": mol["l16_free_gen_pair_idx"].astype(np.int32),
            "views": {
                "topo_live": (
                    mol["l8p_topo_live"].astype(np.float64),
                    mol["ref_topo_live"].astype(np.float64).mean(axis=0),
                    mol["q16_topo_live"].astype(np.float64),
                    False,
                ),
                "desc_15d": (l8p_d_h, ref_d_h.mean(axis=0), q16_d_h, True),
            },
        },
        "broader": {
            "cal_group": mol["broader_cal_group"].astype(np.int32),
            "test_group": mol["broader_test_group"].astype(np.int32),
            "fg_pair_idx": mol["broader_free_gen_pair_idx"].astype(np.int32),
            "views": {
                "topo_live": (
                    mol["broader_cal_topo_live"].astype(np.float64),
                    mol["broader_ref_topo_live"].astype(np.float64).mean(axis=0),
                    mol["broader_test_topo_live"].astype(np.float64),
                    False,
                ),
                "topo_static_e2e": (
                    mol["broader_cal_topo_static_e2e"].astype(np.float64),
                    mol["broader_ref_topo_static_e2e"].astype(np.float64).mean(axis=0),
                    mol["broader_test_topo_static_e2e"].astype(np.float64),
                    False,
                ),
                "desc_15d": (cal_d_b, ref_d_b.mean(axis=0), test_d_b, True),
            },
        },
    }


def make_u_2d(
    panel_views: dict,
    mol_tag: str,
    y_f3: np.ndarray,
    *,
    sign_flips: np.ndarray | None = None,
    swap: bool = False,
) -> np.ndarray:
    cal_x, mu_m, q_x, allow_zero = panel_views["views"][mol_tag]
    cal_g = panel_views["cal_group"]
    test_g = panel_views["test_group"]
    if not swap:
        return fit_pair_diff_direction(
            cal_x, cal_g, y_f3, mu_m, q_x, sign_flips=sign_flips, allow_zero_norm=allow_zero
        ).astype(np.float32)

    out = np.empty((2 * len(test_g), 2), dtype=np.float32)
    out_p = out.reshape(len(test_g), 2, 2)
    for g_idx, (a, b) in enumerate(SITES):
        sp = np.array([0, 1, 2], dtype=np.int32)
        sp[a], sp[b] = b, a
        u = fit_pair_diff_direction(
            cal_x, cal_g, y_f3, mu_m, q_x, site_perm=sp, allow_zero_norm=allow_zero
        ).astype(np.float32).reshape(len(test_g), 2, 2)
        m = test_g == g_idx
        out_p[m] = u[m]
    return out


def make_delta_vec(
    panel_views: dict,
    mol_tag: str,
    y_f3: np.ndarray,
    basis_f3: np.ndarray,
    rad: float,
    *,
    alpha: float = 1.0,
    sign_flips: np.ndarray | None = None,
    swap: bool = False,
) -> np.ndarray:
    u = make_u_2d(panel_views, mol_tag, y_f3, sign_flips=sign_flips, swap=swap)
    return (alpha * rad * (u.astype(np.float64) @ basis_f3.T)).astype(np.float32)


def subset_pair_rows(arr: np.ndarray, pair_idx: np.ndarray) -> np.ndarray:
    """Select molecule rows (2*k,) corresponding to pair indices `pair_idx` from `(..., 2*N_pairs, ...)`."""
    mol_idx = np.empty(2 * len(pair_idx), dtype=np.int32)
    mol_idx[0::2] = 2 * pair_idx
    mol_idx[1::2] = 2 * pair_idx + 1
    return arr[..., mol_idx, :] if arr.ndim == 3 else arr[mol_idx]


def load_checkpoint(spec: dict, device: str):
    from huggingface_hub import snapshot_download
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = Path(
        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            allow_patterns=list(spec["files"]),
            max_workers=4,
        )
    )
    for name, expected in spec["files"].items():
        if digest(local / name) != expected:
            raise ValueError(f"SHA-256 mismatch on {spec['repo']} file {name}")
    shards = {p.name for p in local.glob("*.safetensors")}
    expected_shards = {f for f in spec["files"] if f.endswith(".safetensors")}
    if shards != expected_shards:
        raise ValueError(f"Unexpected safetensors shard set for {spec['repo']}: {shards} vs {expected_shards}")

    kwargs = {"local_files_only": True, "use_safetensors": True, "attn_implementation": "sdpa"}
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
    tf_major = int(version("transformers").split(".")[0])
    kwargs["dtype" if tf_major >= 5 else "torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(str(local), **kwargs).eval()
    if device != "cuda":
        model.to(device)
    if len(model.model.layers) != spec["layers"] or model.config.hidden_size != spec["hidden"]:
        raise ValueError(f"Model geometry mismatch for {spec['repo']}")
    tok = AutoTokenizer.from_pretrained(str(local), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return model, tok, local


def extract_seq_states(model, tok, text: str, layer: int, device: str) -> np.ndarray:
    import torch

    captured = {}

    def _hk(_mod, _args, output):
        h = output[0] if isinstance(output, tuple) else output
        captured["h"] = h.detach()

    hook = model.model.layers[layer - 1].register_forward_hook(_hk)
    try:
        with torch.inference_mode():
            ids = tok.encode(text, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            attn = torch.ones_like(inp)
            _ = model.model(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True)
            return captured["h"].float()[0].cpu().numpy()
    finally:
        hook.remove()


def apply_intervention_tensor(tensor, op_mode: str, patch_pos: int, patch_vec):
    if patch_pos < 0 or patch_pos >= tensor.shape[1]:
        raise ValueError(f"patch_pos {patch_pos} out of range for seq_len {tensor.shape[1]}")
    out = tensor.clone()
    if op_mode == "add_single":
        if patch_vec.shape != (tensor.shape[0], tensor.shape[2]):
            raise ValueError(f"add_single shape mismatch: {patch_vec.shape}")
        out[:, patch_pos, :] = (tensor[:, patch_pos, :].float() + patch_vec.float()).to(tensor.dtype)
    elif op_mode == "add_stream":
        if patch_vec.shape != (tensor.shape[0], tensor.shape[2]):
            raise ValueError(f"add_stream shape mismatch: {patch_vec.shape}")
        out[:, patch_pos:, :] = (tensor[:, patch_pos:, :].float() + patch_vec[:, None, :].float()).to(tensor.dtype)
    elif op_mode == "add_field":
        t_post = tensor.shape[1] - patch_pos
        if patch_vec.shape != (tensor.shape[0], t_post, tensor.shape[2]):
            raise ValueError(f"add_field shape mismatch: {patch_vec.shape} vs {(tensor.shape[0], t_post, tensor.shape[2])}")
        out[:, patch_pos:, :] = (tensor[:, patch_pos:, :].float() + patch_vec.float()).to(tensor.dtype)
    else:
        raise ValueError(f"Unknown intervention op: {op_mode}")
    return out


def forward_with_layer_interventions(
    model, input_ids, attn_mask, patch_pos: int, interventions: dict[int, tuple[str, object]] | None = None
):
    hooks = []
    if interventions:
        for L, (op, vec) in interventions.items():
            def _mk(op_mode: str, patch_vec):
                def _after_block(_mod, _args, output):
                    h = output[0] if isinstance(output, tuple) else output
                    out = apply_intervention_tensor(h, op_mode, patch_pos, patch_vec)
                    return (out, *output[1:]) if isinstance(output, tuple) else out
                return _after_block
            hooks.append(model.model.layers[L - 1].register_forward_hook(_mk(op, vec)))

    try:
        out_h = model.model(
            input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True
        ).last_hidden_state
    finally:
        for hk in hooks:
            hk.remove()
    return out_h


def capture_pre_cut_state(model, input_ids, attn_mask, min_cut: int):
    captured = {}

    def _pre_hook(_mod, args, kwargs):
        h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
        kw = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        captured["h"] = h_in.detach().clone()
        captured["kwargs"] = kw
        return None

    hook = model.model.layers[min_cut].register_forward_pre_hook(_pre_hook, with_kwargs=True)
    try:
        _ = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True)
    finally:
        hook.remove()
    return captured["h"], captured["kwargs"]


def forward_tail_from_layer(
    model, h_pre, layer_kwargs: dict, min_cut: int, patch_pos: int, interventions: dict[int, tuple[str, object]] | None
):
    h = h_pre.clone()
    if interventions and min_cut in interventions:
        op_mode, patch_vec = interventions[min_cut]
        h = apply_intervention_tensor(h, op_mode, patch_pos, patch_vec)
    for idx in range(min_cut, len(model.model.layers)):
        out = model.model.layers[idx](h, **layer_kwargs)
        h = out[0] if isinstance(out, tuple) else out
        layer_1based = idx + 1
        if interventions and layer_1based in interventions:
            op_mode, patch_vec = interventions[layer_1based]
            h = apply_intervention_tensor(h, op_mode, patch_pos, patch_vec)
    return model.model.norm(h)


def check_parity_for_layer(model, tok, neutral_prefix: str, layer: int, device: str) -> dict:
    import torch

    prefix_ids = tok.encode(neutral_prefix, add_special_tokens=False)
    patch_pos = len(prefix_ids) - 1
    suffix_a = tok.encode(" The two groups occupy adjacent carbons of the ring.", add_special_tokens=False)
    suffix_b = tok.encode(" The two groups occupy opposite carbons of the ring.", add_special_tokens=False)
    m = min(len(suffix_a), len(suffix_b))
    tokens = torch.tensor([prefix_ids + suffix_a[:m], prefix_ids + suffix_b[:m]], dtype=torch.long, device=device)
    mask = torch.ones_like(tokens)
    d_model = int(model.config.hidden_size)
    t_post = tokens.shape[1] - patch_pos

    with torch.inference_mode():
        h_nat = model.model(input_ids=tokens, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
        ref_logits = model(input_ids=tokens, attention_mask=mask, use_cache=False, return_dict=True).logits

        zeros = torch.zeros((2, d_model), dtype=torch.float32, device=device)
        zeros_f = torch.zeros((2, t_post, d_model), dtype=torch.float32, device=device)
        probe = torch.full((2, d_model), 0.125, dtype=torch.float32, device=device)
        scales = torch.tensor([0.0625 * (1 + (t % 3)) for t in range(t_post)], dtype=torch.float32, device=device)
        probe_f = scales[None, :, None].expand(2, t_post, d_model).contiguous()

        h_noop_single = forward_with_layer_interventions(model, tokens, mask, patch_pos, {layer: ("add_single", zeros)})
        h_noop_stream = forward_with_layer_interventions(model, tokens, mask, patch_pos, {layer: ("add_stream", zeros)})
        h_noop_field = forward_with_layer_interventions(model, tokens, mask, patch_pos, {layer: ("add_field", zeros_f)})
        h_full_single = forward_with_layer_interventions(model, tokens, mask, patch_pos, {layer: ("add_single", probe)})
        h_full_stream = forward_with_layer_interventions(model, tokens, mask, patch_pos, {layer: ("add_stream", probe)})
        h_full_field = forward_with_layer_interventions(model, tokens, mask, patch_pos, {layer: ("add_field", probe_f)})

        h_pre, kw_pre = capture_pre_cut_state(model, tokens, mask, layer)
        h_tail_noop = forward_tail_from_layer(model, h_pre, kw_pre, layer, patch_pos, {layer: ("add_single", zeros)})
        h_tail_single = forward_tail_from_layer(model, h_pre, kw_pre, layer, patch_pos, {layer: ("add_single", probe)})
        h_tail_stream = forward_tail_from_layer(model, h_pre, kw_pre, layer, patch_pos, {layer: ("add_stream", probe)})
        h_tail_field = forward_tail_from_layer(model, h_pre, kw_pre, layer, patch_pos, {layer: ("add_field", probe_f)})

        def _err(a, b) -> float:
            return float((a.float() - b.float()).abs().max().item())

        cap_chk = {}
        def _hk_chk(_mod, _args, output):
            cap_chk["h"] = (output[0] if isinstance(output, tuple) else output).detach()
        hk_c = model.model.layers[layer - 1].register_forward_hook(_hk_chk)
        try:
            _ = model.model(input_ids=tokens, attention_mask=mask, use_cache=False, return_dict=True)
        finally:
            hk_c.remove()

        out = {
            "noop_single": _err(h_nat, h_noop_single),
            "noop_stream": _err(h_nat, h_noop_stream),
            "noop_field": _err(h_nat, h_noop_field),
            "tail_vs_full_noop": _err(h_nat, h_tail_noop),
            "tail_vs_full_single_probe": _err(h_full_single, h_tail_single),
            "tail_vs_full_stream_probe": _err(h_full_stream, h_tail_stream),
            "tail_vs_full_field_probe": _err(h_full_field, h_tail_field),
            "h_pre_vs_layer_hook": _err(h_pre, cap_chk["h"]),
            "prefix": _err(h_nat[0, : len(prefix_ids)], h_nat[1, : len(prefix_ids)]),
            "before_single": _err(h_nat[:, :patch_pos], h_full_single[:, :patch_pos]),
            "before_stream": _err(h_nat[:, :patch_pos], h_full_stream[:, :patch_pos]),
            "before_field": _err(h_nat[:, :patch_pos], h_full_field[:, :patch_pos]),
            "single_change": _err(h_nat[:, patch_pos:], h_full_single[:, patch_pos:]),
            "stream_change": _err(h_nat[:, patch_pos:], h_full_stream[:, patch_pos:]),
            "field_change": _err(h_nat[:, patch_pos:], h_full_field[:, patch_pos:]),
            "field_minus_stream_post": _err(h_full_field[:, patch_pos + 1 :], h_full_stream[:, patch_pos + 1 :]),
            "head": _err(model.lm_head(h_nat), ref_logits),
        }

    zero_keys = (
        "noop_single", "noop_stream", "noop_field", "tail_vs_full_noop",
        "tail_vs_full_single_probe", "tail_vs_full_stream_probe", "tail_vs_full_field_probe",
        "h_pre_vs_layer_hook", "prefix", "before_single", "before_stream", "before_field", "head",
    )
    pos_keys = ("single_change", "stream_change", "field_change", "field_minus_stream_post")
    if max(out[k] for k in zero_keys) != 0.0 or min(out[k] for k in pos_keys) <= 0.0:
        raise RuntimeError(f"Layer parity check FAILED for layer={layer}: {out}")
    return out


def verify_and_build_panel_specs(tok, panel_text: dict, set_order: list[str]) -> dict:
    p_base = panel_text["base_neutral_prefix"]
    pb_ids = tok.encode(p_base, add_special_tokens=False)
    fam_base = panel_text["base_calibration_prompts"]
    fb_ids_list = [tok.encode(fb, add_special_tokens=False) for fb in fam_base]

    atlas_clause_lens = []
    for c in panel_text["generic_atlas_clauses"]:
        c_ids = tok.encode(c, add_special_tokens=False)
        if not c_ids:
            raise ValueError(f"Empty generic atlas clause: {c!r}")
        if tok.encode(p_base + c, add_special_tokens=False) != pb_ids + c_ids:
            raise ValueError(f"BPE drift on neutral generic atlas clause: {c!r}")
        for ci, fb in enumerate(fam_base):
            if tok.encode(fb + c, add_special_tokens=False) != fb_ids_list[ci] + c_ids:
                raise ValueError(f"BPE drift on fam[{ci}] generic atlas clause: {c!r}")
        atlas_clause_lens.append(len(c_ids))

    specs: list[dict] = []
    set_slices: dict[str, list[int]] = {}
    idx = 0
    for sname in set_order:
        full_conts = panel_text["continuations"][sname]
        for ci, fc in enumerate(full_conts):
            f_ids = tok.encode(p_base + fc, add_special_tokens=False)
            if f_ids != pb_ids + tok.encode(fc, add_special_tokens=False):
                raise ValueError(f"BPE drift on continuation {sname}[{ci}]")
            specs.append(
                {
                    "full_ids": f_ids,
                    "patch_pos": len(pb_ids) - 1,
                    "score_start_tail": len(pb_ids),
                    "score_start_full": len(pb_ids),
                    "set_name": sname,
                }
            )
        set_slices[sname] = [idx, idx + 3]
        idx += 3

    return {
        "pb_ids": pb_ids,
        "pb_len": len(pb_ids),
        "fb_lens": [len(x) for x in fb_ids_list],
        "atlas_clause_lens": atlas_clause_lens,
        "specs": specs,
        "set_slices": set_slices,
    }


def build_generic_frame_atlas(model, tok, panel_text: dict, tok_info: dict, layer: int, device: str) -> dict:
    p_base = panel_text["base_neutral_prefix"]
    fam_base = panel_text["base_calibration_prompts"]
    pb_len = tok_info["pb_len"]
    fb_lens = tok_info["fb_lens"]

    h_neu_list: list[np.ndarray] = []
    h_fam_list: list[np.ndarray] = []
    tok_labels: list[str] = []
    is_post_colon: list[bool] = []

    h_n0 = extract_seq_states(model, tok, p_base, layer, device)[-1]
    h_f0 = np.stack([extract_seq_states(model, tok, fb, layer, device)[-1] for fb in fam_base], axis=0)
    h_neu_list.append(h_n0)
    h_fam_list.append(h_f0)
    tok_labels.append("COLON:::")
    is_post_colon.append(False)

    for ci, clause in enumerate(panel_text["generic_atlas_clauses"]):
        c_ids = tok.encode(clause, add_special_tokens=False)
        hn = extract_seq_states(model, tok, p_base + clause, layer, device)[pb_len:]
        hfs = [extract_seq_states(model, tok, fb + clause, layer, device)[fb_lens[fi]:] for fi, fb in enumerate(fam_base)]
        if hn.shape[0] != len(c_ids):
            raise RuntimeError("Unexpected sequence length during atlas build")
        for ti, tid in enumerate(c_ids):
            h_neu_list.append(hn[ti])
            h_fam_list.append(np.stack([hf[ti] for hf in hfs], axis=0))
            tok_labels.append(f"c{ci}:{ti}:{tok.decode([tid])!r}")
            is_post_colon.append(True)

    h_neu_raw = np.stack(h_neu_list, axis=0).astype(np.float64)
    h_fam_raw = np.stack(h_fam_list, axis=0).astype(np.float64)

    valid_idxs = []
    y_list, basis_list, rad_list, hc_list = [], [], [], []
    for m in range(len(h_neu_list)):
        h3 = h_fam_raw[m]
        mu = h3.mean(axis=0)
        hc = h3 - mu[None, :]
        _, s, vt = np.linalg.svd(hc, full_matrices=False)
        rad = float(np.linalg.norm(hc @ vt[:2].T, axis=1).mean())
        if s[0] > 1e-12 and (s[1] > s[0] * 1e-3) and (rad > 1e-4):
            valid_idxs.append(m)
            basis = vt[:2].T
            y_list.append(hc @ basis)
            basis_list.append(basis)
            rad_list.append(rad)
            hc_list.append(hc)
    if 0 not in valid_idxs:
        raise RuntimeError("Colon entry (m=0) failed conditioning check in generic frame atlas")

    h_neu_v = h_neu_raw[valid_idxs]
    h_neu_mean = h_neu_v.mean(axis=0)
    keys_unit = unit(h_neu_v - h_neu_mean[None, :])
    is_post_v = np.array([is_post_colon[m] for m in valid_idxs], dtype=bool)
    labels_v = [tok_labels[m] for m in valid_idxs]

    y_all = np.stack(y_list, axis=0).astype(np.float64)
    basis_all = np.stack(basis_list, axis=0).astype(np.float64)
    rad_all = np.array(rad_list, dtype=np.float64)
    hc_all = np.stack(hc_list, axis=0).astype(np.float64)
    B_scaled = (rad_all[:, None, None] * np.transpose(basis_all, (0, 2, 1))).astype(np.float32)

    # Exact colon plane (m = 0)
    colon_plane = {
        "y_f3": y_all[0],
        "basis_f3": basis_all[0],
        "rad": float(rad_all[0]),
        "oracle_exact": hc_all[0].astype(np.float32),
    }

    # Norm-preserved post-colon mean plane (averaged over m >= 1, rescaled to mean post-colon radius)
    hc_post_mean = hc_all[is_post_v].mean(axis=0)
    y_pm, _, basis_pm, _, _ = pca_plane_3(hc_post_mean)
    rad_post_target = float(rad_all[is_post_v].mean())
    hc_post_mean_scaled = (
        hc_post_mean * (rad_post_target / max(float(np.linalg.norm(hc_post_mean, axis=1).mean()), 1e-12))
    ).astype(np.float32)

    return {
        "n_raw": len(h_neu_list),
        "n_valid": len(valid_idxs),
        "n_post_valid": int(is_post_v.sum()),
        "labels": labels_v,
        "is_post_colon": is_post_v,
        "h_neu_mean": h_neu_mean,
        "keys_unit": keys_unit,
        "y_all": y_all,
        "basis_all": basis_all,
        "rad_all": rad_all,
        "hc_all": hc_all,
        "B_scaled": B_scaled,
        "colon_plane": colon_plane,
        "post_mean_plane": {
            "y_f3": y_pm,
            "basis_f3": basis_pm,
            "rad": rad_post_target,
            "oracle_exact": hc_post_mean_scaled,
        },
    }


def compute_routing_and_gamma(
    h_neu_post: np.ndarray,
    atlas: dict,
    *,
    tau: float = TAU_PRIMARY,
    post_only: bool = False,
    gamma_max: float = GAMMA_MAX,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Compute centered neutral cosine softmax weights W (T, M_v) and calibration-only norm factor gamma (T,)."""
    q_unit = unit(h_neu_post.astype(np.float64) - atlas["h_neu_mean"][None, :])
    cos_m = q_unit @ atlas["keys_unit"].T  # (T, M_v)
    logits = tau * cos_m
    if post_only:
        mask = atlas["is_post_colon"]
        logits = np.where(mask[None, :], logits, -1e9)
    logits = logits - logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits)
    if post_only:
        ex = np.where(atlas["is_post_colon"][None, :], ex, 0.0)
    w_soft = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)

    r_bar = w_soft @ atlas["rad_all"]  # (T,)
    hc_hat = np.einsum("tm,mkd->tkd", w_soft, atlas["hc_all"])  # (T, 3, D)
    r_hat = np.linalg.norm(hc_hat, axis=-1).mean(axis=-1)  # (T,)
    gamma_raw = r_bar / np.maximum(r_hat, 1e-8)
    n_capped = int(np.sum(gamma_raw > gamma_max))
    gamma = np.minimum(gamma_raw, gamma_max)

    ent = -np.sum(np.where(w_soft > 1e-12, w_soft * np.log(np.maximum(w_soft, 1e-12)), 0.0), axis=-1)
    eff_k = float(np.mean(np.exp(ent)))
    g_stats = {
        "min": float(gamma.min()),
        "mean": float(gamma.mean()),
        "max": float(gamma.max()),
        "max_raw": float(gamma_raw.max()),
        "n_capped": n_capped,
    }
    return w_soft.astype(np.float32), gamma.astype(np.float32), eff_k, g_stats


def score_specs_single_or_field(
    model,
    specs: list[dict],
    layer: int | None,
    op_mode: str | None,
    vec_or_list,
    device: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    pre_cache: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Score unpatched, oracle (3-row tiled), or molecular (1,800-row) arms; returns exact full-dataset mean field norm."""
    import torch
    import torch.nn.functional as F

    if batch_size <= 0 or batch_size % 3 != 0:
        raise ValueError(f"batch_size must be a positive multiple of 3, got {batch_size}")

    n_c = len(specs)
    if op_mode is None:
        mode_kind = "unpatched"
        n_q = 1
        lst = None
    else:
        if layer is None:
            raise ValueError("layer required when op_mode is provided")
        lst = vec_or_list if isinstance(vec_or_list, list) else [vec_or_list] * n_c
        if len(lst) != n_c:
            raise ValueError(f"Expected {n_c} arrays, got {len(lst)}")
        n_q = int(lst[0].shape[0])
        if n_q == 3:
            mode_kind = "oracle"
        elif n_q % batch_size == 0:
            mode_kind = "molecules"
        else:
            raise ValueError(f"n_q={n_q} must be 3 or exact multiple of batch_size={batch_size}")

    tail_mean = np.empty((n_q, n_c), dtype=np.float32)
    tail_sum = np.empty((n_q, n_c), dtype=np.float32)
    full_mean = np.empty((n_q, n_c), dtype=np.float32)
    full_sum = np.empty((n_q, n_c), dtype=np.float32)
    max_copy_spread = 0.0
    norm_sum = 0.0
    norm_count = 0

    with torch.inference_mode():
        for ci, sp in enumerate(specs):
            full_ids = sp["full_ids"]
            patch_pos = int(sp["patch_pos"])
            st_tail = int(sp["score_start_tail"])
            st_full = int(sp["score_start_full"])
            total_len = len(full_ids)
            n_full = total_len - st_full
            n_tail = total_len - st_tail
            tail_off = st_tail - st_full

            base_ids = torch.tensor(full_ids, dtype=torch.long, device=device)
            targets_full = torch.tensor(full_ids[st_full:], dtype=torch.long, device=device)

            def _eval_tile(h_last):
                logits = model.lm_head(h_last[:, st_full - 1 : total_len - 1, :]).float()
                t_flat = targets_full.unsqueeze(0).expand(batch_size, n_full).reshape(-1)
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t_flat, reduction="none")
                tok_lp = -nll.reshape(batch_size, n_full)
                f_sum = tok_lp.sum(dim=-1)
                f_mean = f_sum / float(n_full)
                t_sum = tok_lp[:, tail_off:].sum(dim=-1)
                t_mean = t_sum / float(n_tail)
                return t_mean.cpu().numpy(), t_sum.cpu().numpy(), f_mean.cpu().numpy(), f_sum.cpu().numpy()

            if mode_kind == "unpatched":
                inp = base_ids.unsqueeze(0).expand(batch_size, -1)
                attn = torch.ones_like(inp)
                h_last = forward_with_layer_interventions(model, inp, attn, patch_pos, None)
                tm, ts, fm, fs = _eval_tile(h_last)
                for a in (tm, ts, fm, fs):
                    spread = float(np.max(np.abs(a - a[0])))
                    if spread > max_copy_spread:
                        max_copy_spread = spread
                if max_copy_spread > MAX_TILE_SPREAD_TOL:
                    raise RuntimeError(f"Unpatched tile spread {max_copy_spread} > {MAX_TILE_SPREAD_TOL}")
                tail_mean[0, ci], tail_sum[0, ci], full_mean[0, ci], full_sum[0, ci] = tm[0], ts[0], fm[0], fs[0]
                continue

            cache_key = (int(layer), tuple(full_ids), int(batch_size))
            if pre_cache is not None and cache_key in pre_cache:
                h_pre, kw_pre = pre_cache[cache_key]
            else:
                inp_b = base_ids.unsqueeze(0).expand(batch_size, -1)
                attn_b = torch.ones_like(inp_b)
                h_pre, kw_pre = capture_pre_cut_state(model, inp_b, attn_b, int(layer))
                if pre_cache is not None:
                    pre_cache[cache_key] = (h_pre, kw_pre)

            if mode_kind == "oracle":
                reps = batch_size // 3
                arr = lst[ci]
                tile_dims = (reps, 1) if arr.ndim == 2 else (reps, 1, 1)
                pv = torch.tensor(np.tile(arr, tile_dims), dtype=torch.float32, device=device)
                h_last = forward_tail_from_layer(model, h_pre, kw_pre, int(layer), patch_pos, {int(layer): (op_mode, pv)})
                tm, ts, fm, fs = _eval_tile(h_last)
                for a in (tm, ts, fm, fs):
                    r = a.reshape(reps, 3)
                    spread = float(np.max(np.abs(r - r[0:1])))
                    if spread > max_copy_spread:
                        max_copy_spread = spread
                if max_copy_spread > MAX_TILE_SPREAD_TOL:
                    raise RuntimeError(f"Oracle tile spread {max_copy_spread} > {MAX_TILE_SPREAD_TOL}")
                tail_mean[:, ci], tail_sum[:, ci], full_mean[:, ci], full_sum[:, ci] = tm[:3], ts[:3], fm[:3], fs[:3]
            else:
                arr = lst[ci]
                for s0 in range(0, n_q, batch_size):
                    s1 = s0 + batch_size
                    pv = torch.tensor(arr[s0:s1], dtype=torch.float32, device=device)
                    nrms = pv.norm(dim=-1)
                    norm_sum += float(nrms.sum().item())
                    norm_count += int(nrms.numel())
                    h_last = forward_tail_from_layer(model, h_pre, kw_pre, int(layer), patch_pos, {int(layer): (op_mode, pv)})
                    tm, ts, fm, fs = _eval_tile(h_last)
                    tail_mean[s0:s1, ci], tail_sum[s0:s1, ci] = tm, ts
                    full_mean[s0:s1, ci], full_sum[s0:s1, ci] = fm, fs

    mean_norm = norm_sum / max(norm_count, 1)
    return tail_mean, tail_sum, full_mean, full_sum, max_copy_spread, float(mean_norm)


def score_norm_frame_field_molecules(
    model,
    specs: list[dict],
    layer: int,
    w_by_cont: list[np.ndarray],
    gamma_by_cont: list[np.ndarray],
    u_all: np.ndarray,
    B_scaled: np.ndarray,
    alpha: float,
    device: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    pre_cache: dict | None = None,
    *,
    return_norms: bool = False,
    prepend_colon_vec: np.ndarray | None = None,
) -> tuple:
    """Exact rank-2 GPU evaluation of norm-preserved frame transport with optional exact per-(mol,tok) norm capture & colon toggle."""
    import torch
    import torch.nn.functional as F

    n_c = len(specs)
    n_q = int(u_all.shape[1])
    if n_q % batch_size != 0:
        raise ValueError(f"n_q={n_q} must be exact multiple of batch_size={batch_size}")

    u_t = torch.tensor(u_all, dtype=torch.float32, device=device)    # (M_v, n_q, 2)
    B_t = torch.tensor(B_scaled, dtype=torch.float32, device=device)  # (M_v, 2, D)
    col_t = torch.tensor(prepend_colon_vec, dtype=torch.float32, device=device) if prepend_colon_vec is not None else None

    tail_mean = np.empty((n_q, n_c), dtype=np.float32)
    tail_sum = np.empty((n_q, n_c), dtype=np.float32)
    full_mean = np.empty((n_q, n_c), dtype=np.float32)
    full_sum = np.empty((n_q, n_c), dtype=np.float32)
    norms_by_cont: list[np.ndarray] | None = [] if return_norms else None
    norm_sum = 0.0
    norm_count = 0

    with torch.inference_mode():
        for ci, sp in enumerate(specs):
            full_ids = sp["full_ids"]
            patch_pos = int(sp["patch_pos"])
            st_tail = int(sp["score_start_tail"])
            st_full = int(sp["score_start_full"])
            total_len = len(full_ids)
            n_full = total_len - st_full
            n_tail = total_len - st_tail
            tail_off = st_tail - st_full

            base_ids = torch.tensor(full_ids, dtype=torch.long, device=device)
            targets_full = torch.tensor(full_ids[st_full:], dtype=torch.long, device=device)
            cache_key = (int(layer), tuple(full_ids), int(batch_size))
            if pre_cache is not None and cache_key in pre_cache:
                h_pre, kw_pre = pre_cache[cache_key]
            else:
                inp_b = base_ids.unsqueeze(0).expand(batch_size, -1)
                attn_b = torch.ones_like(inp_b)
                h_pre, kw_pre = capture_pre_cut_state(model, inp_b, attn_b, int(layer))
                if pre_cache is not None:
                    pre_cache[cache_key] = (h_pre, kw_pre)

            W_t = torch.tensor(w_by_cont[ci], dtype=torch.float32, device=device)      # (T_dyn, M_v)
            G_t = torch.tensor(gamma_by_cont[ci], dtype=torch.float32, device=device)  # (T_dyn,)
            WG_t = W_t * G_t[:, None]  # (T_dyn, M_v)
            c_norms = np.empty((n_q, W_t.shape[0]), dtype=np.float32) if return_norms else None

            for s0 in range(0, n_q, batch_size):
                s1 = s0 + batch_size
                field_b = alpha * torch.einsum("tm,mbk,mkd->btd", WG_t, u_t[:, s0:s1, :], B_t)
                if c_norms is not None:
                    c_norms[s0:s1] = field_b.norm(dim=-1).cpu().numpy()
                if col_t is not None:
                    field_b = torch.cat([col_t[s0:s1, None, :], field_b], dim=1)
                nrms = field_b.norm(dim=-1)
                norm_sum += float(nrms.sum().item())
                norm_count += int(nrms.numel())
                h_last = forward_tail_from_layer(
                    model, h_pre, kw_pre, int(layer), patch_pos, {int(layer): ("add_field", field_b)}
                )
                logits = model.lm_head(h_last[:, st_full - 1 : total_len - 1, :]).float()
                t_flat = targets_full.unsqueeze(0).expand(batch_size, n_full).reshape(-1)
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t_flat, reduction="none")
                tok_lp = -nll.reshape(batch_size, n_full)
                f_sum = tok_lp.sum(dim=-1)
                f_mean = f_sum / float(n_full)
                t_sum = tok_lp[:, tail_off:].sum(dim=-1)
                t_mean = t_sum / float(n_tail)
                tail_mean[s0:s1, ci] = t_mean.cpu().numpy()
                tail_sum[s0:s1, ci] = t_sum.cpu().numpy()
                full_mean[s0:s1, ci] = f_mean.cpu().numpy()
                full_sum[s0:s1, ci] = f_sum.cpu().numpy()
            if norms_by_cont is not None and c_norms is not None:
                norms_by_cont.append(c_norms)

    mean_nrm = float(norm_sum / max(norm_count, 1))
    if return_norms:
        return tail_mean, tail_sum, full_mean, full_sum, mean_nrm, norms_by_cont
    return tail_mean, tail_sum, full_mean, full_sum, mean_nrm


def score_norm_matched_const_molecules(
    model,
    specs: list[dict],
    layer: int,
    const_dir_unit: np.ndarray,
    target_norms_by_cont: list[np.ndarray],
    device: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    pre_cache: dict | None = None,
    *,
    prepend_colon_vec: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Score constant post-colon direction scaled to exact realized per-(molecule, token) L2 norms of dyn_post_only."""
    import torch
    import torch.nn.functional as F

    n_c = len(specs)
    n_q = int(const_dir_unit.shape[0])
    if n_q % batch_size != 0:
        raise ValueError(f"n_q={n_q} must be exact multiple of batch_size={batch_size}")

    dir_t = torch.tensor(const_dir_unit, dtype=torch.float32, device=device)  # (n_q, D), unit or zero
    dir_nonzero = dir_t.norm(dim=-1) > 1e-6
    col_t = torch.tensor(prepend_colon_vec, dtype=torch.float32, device=device) if prepend_colon_vec is not None else None

    tail_mean = np.empty((n_q, n_c), dtype=np.float32)
    tail_sum = np.empty((n_q, n_c), dtype=np.float32)
    full_mean = np.empty((n_q, n_c), dtype=np.float32)
    full_sum = np.empty((n_q, n_c), dtype=np.float32)
    norm_sum = 0.0
    norm_count = 0
    max_norm_err = 0.0

    with torch.inference_mode():
        for ci, sp in enumerate(specs):
            full_ids = sp["full_ids"]
            patch_pos = int(sp["patch_pos"])
            st_tail = int(sp["score_start_tail"])
            st_full = int(sp["score_start_full"])
            total_len = len(full_ids)
            n_full = total_len - st_full
            n_tail = total_len - st_tail
            tail_off = st_tail - st_full

            base_ids = torch.tensor(full_ids, dtype=torch.long, device=device)
            targets_full = torch.tensor(full_ids[st_full:], dtype=torch.long, device=device)
            cache_key = (int(layer), tuple(full_ids), int(batch_size))
            if pre_cache is not None and cache_key in pre_cache:
                h_pre, kw_pre = pre_cache[cache_key]
            else:
                inp_b = base_ids.unsqueeze(0).expand(batch_size, -1)
                attn_b = torch.ones_like(inp_b)
                h_pre, kw_pre = capture_pre_cut_state(model, inp_b, attn_b, int(layer))
                if pre_cache is not None:
                    pre_cache[cache_key] = (h_pre, kw_pre)

            tn_all = target_norms_by_cont[ci]  # (n_q, T_post_only)
            for s0 in range(0, n_q, batch_size):
                s1 = s0 + batch_size
                tn_b = torch.tensor(tn_all[s0:s1], dtype=torch.float32, device=device)  # (B, T_post_only)
                field_post = dir_t[s0:s1, None, :] * tn_b[:, :, None]
                nz = dir_nonzero[s0:s1]
                if bool(nz.any()):
                    err = float((field_post[nz].norm(dim=-1) - tn_b[nz]).abs().max().item())
                    if err > max_norm_err:
                        max_norm_err = err
                field_b = torch.cat([col_t[s0:s1, None, :], field_post], dim=1) if col_t is not None else field_post
                nrms = field_b.norm(dim=-1)
                norm_sum += float(nrms.sum().item())
                norm_count += int(nrms.numel())
                h_last = forward_tail_from_layer(
                    model, h_pre, kw_pre, int(layer), patch_pos, {int(layer): ("add_field", field_b)}
                )
                logits = model.lm_head(h_last[:, st_full - 1 : total_len - 1, :]).float()
                t_flat = targets_full.unsqueeze(0).expand(batch_size, n_full).reshape(-1)
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t_flat, reduction="none")
                tok_lp = -nll.reshape(batch_size, n_full)
                f_sum = tok_lp.sum(dim=-1)
                f_mean = f_sum / float(n_full)
                t_sum = tok_lp[:, tail_off:].sum(dim=-1)
                t_mean = t_sum / float(n_tail)
                tail_mean[s0:s1, ci] = t_mean.cpu().numpy()
                tail_sum[s0:s1, ci] = t_sum.cpu().numpy()
                full_mean[s0:s1, ci] = f_mean.cpu().numpy()
                full_sum[s0:s1, ci] = f_sum.cpu().numpy()

    if max_norm_err > 1e-5:
        raise RuntimeError(f"Per-(mol,tok) norm matching exceeded 1e-5: {max_norm_err}")
    return tail_mean, tail_sum, full_mean, full_sum, float(norm_sum / max(norm_count, 1)), max_norm_err


def generate_free_closed_loop(
    model,
    tok,
    prompt_ids: list[int],
    colon_pos: int,
    layer: int,
    atlas: dict,
    *,
    mode: str,
    u_all: np.ndarray | None = None,
    alpha: float = ALPHA_PRIMARY,
    tau: float = TAU_PRIMARY,
    max_new_tokens: int = MAX_NEW_TOKENS,
    device: str = "cuda",
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[np.ndarray, list[str], dict]:
    """Closed-loop greedy autoregressive generation with exact per-token norm-preserved frame transport."""
    import torch

    if batch_size <= 0 or batch_size % 3 != 0:
        raise ValueError(f"batch_size must be a positive multiple of 3, got {batch_size}")

    h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)  # (D,)
    keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)     # (M_v, D)
    rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)        # (M_v,)
    hc_t = torch.tensor(atlas["hc_all"], dtype=torch.float32, device=device)          # (M_v, 3, D)
    B_t = torch.tensor(atlas["B_scaled"], dtype=torch.float32, device=device)         # (M_v, 2, D)

    def _compute_wg(h_neu_post):
        q = h_neu_post.float() - h_mean_t[None, None, :]
        q_u = q / torch.clamp(q.norm(dim=-1, keepdim=True), min=1e-12)
        logits = tau * torch.einsum("btd,md->btm", q_u, keys_t)
        W = torch.softmax(logits, dim=-1)
        r_bar = torch.einsum("btm,m->bt", W, rad_t)
        hc_hat = torch.einsum("btm,mkd->btkd", W, hc_t)
        r_hat = hc_hat.norm(dim=-1).mean(dim=-1)
        gamma_raw = r_bar / torch.clamp(r_hat, min=1e-8)
        n_cap = int((gamma_raw > GAMMA_MAX).sum().item())
        gamma = torch.clamp(gamma_raw, max=GAMMA_MAX)
        return W, gamma, float(gamma.mean().item()), float(gamma.max().item()), n_cap

    base_row = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    gamma_means, gamma_maxs = [], []
    total_capped = 0
    norm_sum, norm_count = 0.0, 0
    tile_mismatch = 0

    with torch.inference_mode():
        if mode == "unpatched":
            seq = base_row.unsqueeze(0).expand(batch_size, -1).clone()
            for _ in range(max_new_tokens):
                attn = torch.ones_like(seq)
                h_pre, kw_pre = capture_pre_cut_state(model, seq, attn, layer)
                h_last = forward_tail_from_layer(model, h_pre, kw_pre, layer, colon_pos, None)
                next_tok = model.lm_head(h_last[:, -1, :]).float().argmax(dim=-1, keepdim=True)
                seq = torch.cat([seq, next_tok], dim=1)
            gen_all = seq[:, len(prompt_ids) :].cpu().numpy().astype(np.int32)
            tile_mismatch = int(np.sum(gen_all != gen_all[0:1]))
            if tile_mismatch != 0:
                raise RuntimeError(f"Unpatched free-gen batch copy mismatch: {tile_mismatch}")
            gen_ids = gen_all[0:1]
        elif mode == "oracle":
            reps = batch_size // 3
            site_idx = torch.tensor(np.tile(np.arange(3, dtype=np.int64), reps), dtype=torch.long, device=device)
            # v_m: (M_v, B, D) where site s gets hc_t[:, s, :]
            v_m = hc_t[:, site_idx, :]
            seq = base_row.unsqueeze(0).expand(batch_size, -1).clone()
            for _ in range(max_new_tokens):
                attn = torch.ones_like(seq)
                h_pre, kw_pre = capture_pre_cut_state(model, seq, attn, layer)
                W, gamma, gm, gx, ncap = _compute_wg(h_pre[:, colon_pos:, :])
                gamma_means.append(gm)
                gamma_maxs.append(gx)
                total_capped += ncap
                WG = W * gamma.unsqueeze(-1)
                field = alpha * torch.einsum("btm,mbd->btd", WG, v_m)
                nrms = field.norm(dim=-1)
                norm_sum += float(nrms.sum().item())
                norm_count += int(nrms.numel())
                h_last = forward_tail_from_layer(model, h_pre, kw_pre, layer, colon_pos, {layer: ("add_field", field)})
                next_tok = model.lm_head(h_last[:, -1, :]).float().argmax(dim=-1, keepdim=True)
                seq = torch.cat([seq, next_tok], dim=1)
            gen_all = seq[:, len(prompt_ids) :].cpu().numpy().astype(np.int32)
            reshaped = gen_all.reshape(reps, 3, max_new_tokens)
            tile_mismatch = int(np.sum(reshaped != reshaped[0:1]))
            if tile_mismatch != 0:
                raise RuntimeError(f"Oracle free-gen tile mismatch: {tile_mismatch}")
            gen_ids = reshaped[0]
        elif mode == "molecules":
            if u_all is None:
                raise ValueError("u_all required for molecules free generation")
            n_q = int(u_all.shape[1])
            if n_q % batch_size != 0:
                raise ValueError(f"n_q={n_q} must be exact multiple of batch_size={batch_size}")
            u_t = torch.tensor(u_all, dtype=torch.float32, device=device)
            gen_ids = np.empty((n_q, max_new_tokens), dtype=np.int32)
            for s0 in range(0, n_q, batch_size):
                s1 = s0 + batch_size
                v_m = torch.einsum("mbk,mkd->mbd", u_t[:, s0:s1, :], B_t)  # (M_v, B, D)
                seq = base_row.unsqueeze(0).expand(batch_size, -1).clone()
                for _ in range(max_new_tokens):
                    attn = torch.ones_like(seq)
                    h_pre, kw_pre = capture_pre_cut_state(model, seq, attn, layer)
                    W, gamma, gm, gx, ncap = _compute_wg(h_pre[:, colon_pos:, :])
                    gamma_means.append(gm)
                    gamma_maxs.append(gx)
                    total_capped += ncap
                    WG = W * gamma.unsqueeze(-1)
                    field = alpha * torch.einsum("btm,mbd->btd", WG, v_m)
                    nrms = field.norm(dim=-1)
                    norm_sum += float(nrms.sum().item())
                    norm_count += int(nrms.numel())
                    h_last = forward_tail_from_layer(model, h_pre, kw_pre, layer, colon_pos, {layer: ("add_field", field)})
                    next_tok = model.lm_head(h_last[:, -1, :]).float().argmax(dim=-1, keepdim=True)
                    seq = torch.cat([seq, next_tok], dim=1)
                gen_ids[s0:s1] = seq[:, len(prompt_ids) :].cpu().numpy().astype(np.int32)
        else:
            raise ValueError(f"Unknown free-gen mode: {mode}")

    texts_out = [tok.decode(row.tolist(), skip_special_tokens=True) for row in gen_ids]
    stats = {
        "n_rows": int(gen_ids.shape[0]),
        "max_new_tokens": int(max_new_tokens),
        "mean_field_norm": float(norm_sum / max(norm_count, 1)),
        "mean_gamma": float(np.mean(gamma_means)) if gamma_means else 1.0,
        "max_gamma": float(np.max(gamma_maxs)) if gamma_maxs else 1.0,
        "total_gamma_capped": int(total_capped),
        "tile_mismatch": int(tile_mismatch),
    }
    return gen_ids, texts_out, stats


def check_parity_for_free_gen(model, tok, prompt_str: str, colon_pos: int, layer: int, atlas: dict, device: str) -> dict:
    """Verify exact 0.0 zero-alpha closed-loop parity, active logit shift, and CPU-vs-GPU routing/gamma agreement."""
    import torch

    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    steps = 6
    b_test = 6  # 2 * 3 oracle copies

    with torch.inference_mode():
        # Reference unmodified greedy decoding (exact same last-token lm_head projection shape)
        seq_ref = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).expand(b_test, -1).clone()
        ref_logits_steps = []
        h_ref_0 = None
        for step_i in range(steps):
            h_ref = model.model(input_ids=seq_ref, attention_mask=torch.ones_like(seq_ref), use_cache=False, return_dict=True).last_hidden_state
            if step_i == 0:
                h_ref_0 = h_ref
            lg = model.lm_head(h_ref[:, -1, :]).float()
            ref_logits_steps.append(lg)
            seq_ref = torch.cat([seq_ref, lg.argmax(dim=-1, keepdim=True)], dim=1)
        ref_gen = seq_ref[:, len(prompt_ids) :].cpu().numpy().astype(np.int32)

        # Zero-alpha closed-loop decoding (must match ref_gen token-for-token and exact 0.0 hidden/logit diff)
        gen_zero, _, st_zero = generate_free_closed_loop(
            model, tok, prompt_ids, colon_pos, layer, atlas,
            mode="oracle", alpha=0.0, tau=TAU_PRIMARY, max_new_tokens=steps, device=device, batch_size=b_test,
        )
        # Verify step-0 exact hidden & logit match and active logit shift
        base_t = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).expand(b_test, -1)
        h_pre, kw_pre = capture_pre_cut_state(model, base_t, torch.ones_like(base_t), layer)
        h_zero = forward_tail_from_layer(model, h_pre, kw_pre, layer, colon_pos, None)
        step0_zero_h_err = float((h_zero.float() - h_ref_0.float()).abs().max().item())
        step0_zero_logit_err = float((model.lm_head(h_zero[:, -1, :]).float() - ref_logits_steps[0]).abs().max().item())

        # CPU vs GPU step-0 routing & gamma check
        h_neu_np = h_pre[0, colon_pos:, :].float().cpu().numpy()
        w_cpu, g_cpu, _, _ = compute_routing_and_gamma(h_neu_np, atlas, tau=TAU_PRIMARY, post_only=False)
        h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)
        keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)
        rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)
        hc_t = torch.tensor(atlas["hc_all"], dtype=torch.float32, device=device)
        q = h_pre[0:1, colon_pos:, :].float() - h_mean_t[None, None, :]
        q_u = q / torch.clamp(q.norm(dim=-1, keepdim=True), min=1e-12)
        w_gpu = torch.softmax(TAU_PRIMARY * torch.einsum("btd,md->btm", q_u, keys_t), dim=-1)
        r_bar = torch.einsum("btm,m->bt", w_gpu, rad_t)
        r_hat = torch.einsum("btm,mkd->btkd", w_gpu, hc_t).norm(dim=-1).mean(dim=-1)
        g_gpu = torch.clamp(r_bar / torch.clamp(r_hat, min=1e-8), max=GAMMA_MAX)
        w_diff = float(np.max(np.abs(w_gpu[0].cpu().numpy() - w_cpu)))
        g_diff = float(np.max(np.abs(g_gpu[0].cpu().numpy() - g_cpu)))

        # Active oracle generation + active step-0 logit shift check
        gen_act, _, st_act = generate_free_closed_loop(
            model, tok, prompt_ids, colon_pos, layer, atlas,
            mode="oracle", alpha=ALPHA_PRIMARY, tau=TAU_PRIMARY, max_new_tokens=steps, device=device, batch_size=b_test,
        )
        site_idx = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long, device=device)
        v_m = hc_t[:, site_idx, :]
        WG = (w_gpu * g_gpu.unsqueeze(-1)).expand(b_test, -1, -1)
        field_act = ALPHA_PRIMARY * torch.einsum("btm,mbd->btd", WG, v_m)
        h_act = forward_tail_from_layer(model, h_pre, kw_pre, layer, colon_pos, {layer: ("add_field", field_act)})
        active_logit_shift = float((model.lm_head(h_act[:, -1, :]).float() - ref_logits_steps[0]).abs().max().item())
        pre_colon_err = float((h_act[:, :colon_pos] - h_zero[:, :colon_pos]).abs().max().item())

    ref_batch_mismatch = int(np.sum(ref_gen != ref_gen[0:1]))
    token_mismatches = int(np.sum(gen_zero != ref_gen[:3]))
    out = {
        "ref_batch_mismatch": ref_batch_mismatch,
        "zero_alpha_token_mismatches": token_mismatches,
        "step0_zero_h_err": step0_zero_h_err,
        "step0_zero_logit_err": step0_zero_logit_err,
        "pre_colon_err": pre_colon_err,
        "zero_tile_mismatch": st_zero["tile_mismatch"],
        "active_tile_mismatch": st_act["tile_mismatch"],
        "cpu_vs_gpu_w_max_diff": w_diff,
        "cpu_vs_gpu_gamma_max_diff": g_diff,
        "active_logit_shift": active_logit_shift,
    }
    if (
        ref_batch_mismatch != 0
        or token_mismatches != 0
        or step0_zero_h_err != 0.0
        or step0_zero_logit_err != 0.0
        or pre_colon_err != 0.0
        or st_zero["tile_mismatch"] != 0
        or st_act["tile_mismatch"] != 0
        or w_diff > 1e-5
        or g_diff > 1e-5
        or active_logit_shift <= 0.0
    ):
        raise RuntimeError(f"Free-gen parity check FAILED: {out}")
    return out


def resolve_execution_commit(explicit_commit: str | None) -> tuple[str, bool]:
    if explicit_commit is not None:
        c = explicit_commit.strip().lower()
        if len(c) != 40 or any(ch not in "0123456789abcdef" for ch in c):
            raise ValueError(f"Invalid --execution-commit (expected 40-char git SHA): {explicit_commit!r}")
        return c, False
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    code_dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no", "experiments", "zero_nn"],
            text=True,
        ).strip()
    )
    exp_dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "experiments/molecular_2d_wording_blind_v2"],
            text=True,
        ).strip()
    )
    return commit, (code_dirty or exp_dirty)


def save_outputs(out_dir: Path, npz_data: dict[str, np.ndarray], free_gen_data: dict, meta: dict) -> None:
    tmp_npz = out_dir / "part_wording_blind_v2.tmp.npz"
    final_npz = out_dir / "part_wording_blind_v2.npz"
    np.savez_compressed(tmp_npz, **npz_data)
    tmp_npz.replace(final_npz)

    tmp_fg = out_dir / "free_gen.tmp.json"
    final_fg = out_dir / "free_gen.json"
    tmp_fg.write_text(json.dumps(free_gen_data, sort_keys=True, indent=1, allow_nan=False) + "\n")
    tmp_fg.replace(final_fg)

    tmp_meta = out_dir / "run_meta.tmp.json"
    final_meta = out_dir / "run_meta.json"
    tmp_meta.write_text(json.dumps(meta, sort_keys=True, indent=1, allow_nan=False) + "\n")
    tmp_meta.replace(final_meta)


def run_experiment(
    bundle_dir: Path,
    out_dir: Path,
    *,
    device: str = "cuda",
    batch_size: int = DEFAULT_BATCH_SIZE,
    execution_commit: str | None = None,
    allow_dirty: bool = False,
    prune_hf_cache_after_model: bool = False,
    model_tok_map: dict | None = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    exec_commit, exec_dirty = resolve_execution_commit(execution_commit)
    if exec_dirty and not allow_dirty:
        raise RuntimeError("Refusing to run M2D-L18 from dirty git checkout. Commit first or pass --allow-dirty.")

    manifest = json.loads((bundle_dir / "manifest.json").read_bytes())
    for name, expected in manifest.items():
        if digest(bundle_dir / name) != expected:
            raise ValueError(f"Bundle integrity failure on {name}")
    lock = json.loads((bundle_dir / "lock.json").read_bytes())
    texts = json.loads((bundle_dir / "texts.json").read_bytes())
    mol = dict(np.load(bundle_dir / "molecular_l18.npz"))
    panel_views_map = build_panel_mol_views(mol)

    for pname in ("l16_fresh", "broader"):
        n_q = 2 * len(panel_views_map[pname]["test_group"])
        n_fg = 2 * len(panel_views_map[pname]["fg_pair_idx"])
        if n_q % batch_size != 0 or n_fg % batch_size != 0 or batch_size % 3 != 0:
            raise ValueError(f"batch_size={batch_size} incompatible with {pname} (n_q={n_q}, n_fg={n_fg})")

    npz_data: dict[str, np.ndarray] = {}
    free_gen_data: dict = {"experiment": "M2D-L18", "models": {}}
    max_spread_global = 0.0

    def _store_scores(prefix: str, tm, ts, fm, fs, spread: float = 0.0):
        nonlocal max_spread_global
        if spread > max_spread_global:
            max_spread_global = spread
        npz_data[f"{prefix}__tail_mean_lp"] = tm
        npz_data[f"{prefix}__tail_sum_lp"] = ts
        npz_data[f"{prefix}__full_mean_lp"] = fm
        npz_data[f"{prefix}__full_sum_lp"] = fs

    meta: dict = {
        "experiment": "M2D-L18",
        "tier": lock["tier"],
        "seed": SEED,
        "lam_diff": LAM_DIFF,
        "tau_primary": TAU_PRIMARY,
        "alpha_primary": ALPHA_PRIMARY,
        "gamma_max": GAMMA_MAX,
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "device": device,
        "precision": "bfloat16" if device == "cuda" else "float32_or_mock",
        "bundle_lock": lock,
        "execution_commit": exec_commit,
        "execution_dirty": exec_dirty,
        "run_gpu_sha256": digest(Path(__file__).resolve()),
        "models": {},
    }

    model_configs = [
        {"mkey": "qwen", "primary_cut": 21},
        {"mkey": "olmo2", "primary_cut": 24},
    ]

    for cfg in model_configs:
        mkey = cfg["mkey"]
        p_cut = cfg["primary_cut"]
        t_mod = time.time()
        print(f"\n==================== M2D-L18 MODEL: {mkey} (primary=cut{p_cut}) ====================", flush=True)

        local_snapshot: Path | None = None
        if model_tok_map is None:
            import torch
            torch.manual_seed(SEED)
            torch.set_grad_enabled(False)
            model, tok, local_snapshot = load_checkpoint(lock["models"][mkey], device)
        else:
            model, tok = model_tok_map[mkey]

        tok_hal = verify_and_build_panel_specs(tok, texts["halogen"], texts["halogen"]["set_order"])
        tok_broader = verify_and_build_panel_specs(tok, texts["broader"], texts["broader"]["set_order"])

        # Verify free-gen prompts have zero BPE drift against base prefixes
        for fg_name, fg_cfg in texts["free_gen_prompts"].items():
            akey = fg_cfg["atlas_key"]
            base_str = texts[akey]["base_neutral_prefix"]
            lead_suf = fg_cfg["lead_suffix"]
            b_ids = tok.encode(base_str, add_special_tokens=False)
            l_ids = tok.encode(lead_suf, add_special_tokens=False) if lead_suf else []
            if tok.encode(base_str + lead_suf, add_special_tokens=False) != b_ids + l_ids:
                raise ValueError(f"[{mkey}] BPE drift on free-gen prompt {fg_name}")

        # Build both strictly wording-blind generic frame atlases at primary cut
        atlas_hal = build_generic_frame_atlas(model, tok, texts["halogen"], tok_hal, p_cut, device)
        atlas_broader = build_generic_frame_atlas(model, tok, texts["broader"], tok_broader, p_cut, device)
        atlases = {"halogen": atlas_hal, "broader": atlas_broader}

        # Preflight exact 0.0 parity on primary layer AND closed-loop free generation
        parity = {
            f"cut{p_cut}_halogen": check_parity_for_layer(model, tok, texts["halogen"]["base_neutral_prefix"], p_cut, device),
            f"cut{p_cut}_broader": check_parity_for_layer(model, tok, texts["broader"]["base_neutral_prefix"], p_cut, device),
            "free_gen_halogen": check_parity_for_free_gen(
                model, tok,
                texts["halogen"]["base_neutral_prefix"] + texts["free_gen_prompts"]["gen_lead_hal"]["lead_suffix"],
                tok_hal["pb_len"] - 1, p_cut, atlas_hal, device,
            ),
            "free_gen_broader": check_parity_for_free_gen(
                model, tok,
                texts["broader"]["base_neutral_prefix"] + texts["free_gen_prompts"]["gen_lead_broader"]["lead_suffix"],
                tok_broader["pb_len"] - 1, p_cut, atlas_broader, device,
            ),
        }
        print(f"[{mkey}] All layer + closed-loop free-gen preflight parity checks PASS (exact 0.0)!", flush=True)

        mod_meta: dict = {
            "repo": lock["models"][mkey]["repo"],
            "revision": lock["models"][mkey]["revision"],
            "primary_cut": p_cut,
            "parity": parity,
            "atlas_stats": {},
            "token_info": {
                "halogen": {"pb_len": tok_hal["pb_len"], "set_order": texts["halogen"]["set_order"], "set_slices": tok_hal["set_slices"]},
                "broader": {"pb_len": tok_broader["pb_len"], "set_order": texts["broader"]["set_order"], "set_slices": tok_broader["set_slices"]},
            },
            "oracles": {"l16_fresh": [], "broader": []},
            "arms": {"l16_fresh": [], "broader": []},
            "field_norm_diagnostics": {"l16_fresh": {}, "broader": {}},
            "norm_match_diagnostics": {"l16_fresh": {}, "broader": {}},
            "gamma_diagnostics": {},
            "free_gen_stats": {},
        }
        meta["models"][mkey] = mod_meta
        free_gen_data["models"][mkey] = {}

        import torch

        def _precompute_panel_cache_and_weights(panel_key: str, tok_info_p: dict, atlas_p: dict):
            specs_full = tok_info_p["specs"]
            specs_post = [{**sp, "patch_pos": int(sp["patch_pos"]) + 1} for sp in specs_full]
            pre_cache: dict = {}
            w_full_l, g_full_l, ek_full_l, gs_full_l = [], [], [], []
            w_post_l, g_post_l, ek_post_l, gs_post_l = [], [], [], []
            with torch.inference_mode():
                for sp in specs_full:
                    full_ids = sp["full_ids"]
                    ppos = int(sp["patch_pos"])
                    base_ids = torch.tensor(full_ids, dtype=torch.long, device=device)
                    inp_b = base_ids.unsqueeze(0).expand(batch_size, -1)
                    attn_b = torch.ones_like(inp_b)
                    h_pre, kw_pre = capture_pre_cut_state(model, inp_b, attn_b, p_cut)
                    pre_cache[(p_cut, tuple(full_ids), batch_size)] = (h_pre, kw_pre)
                    h_np = h_pre[0, ppos:, :].float().cpu().numpy()
                    wf, gf, ekf, gsf = compute_routing_and_gamma(h_np, atlas_p, tau=TAU_PRIMARY, post_only=False)
                    wp, gp, ekp, gsp = compute_routing_and_gamma(h_np[1:], atlas_p, tau=TAU_PRIMARY, post_only=True)
                    w_full_l.append(wf)
                    g_full_l.append(gf)
                    ek_full_l.append(ekf)
                    gs_full_l.append(gsf)
                    w_post_l.append(wp)
                    g_post_l.append(gp)
                    ek_post_l.append(ekp)
                    gs_post_l.append(gsp)

            mod_meta["atlas_stats"][panel_key] = {
                "n_raw": atlas_p["n_raw"],
                "n_valid": atlas_p["n_valid"],
                "n_post_valid": atlas_p["n_post_valid"],
                "mean_rad": float(atlas_p["rad_all"].mean()),
                "colon_rad": float(atlas_p["colon_plane"]["rad"]),
                "post_mean_rad": float(atlas_p["post_mean_plane"]["rad"]),
                "mean_eff_k_with_colon": float(np.mean(ek_full_l)),
                "mean_eff_k_post_only": float(np.mean(ek_post_l)),
            }
            mod_meta["gamma_diagnostics"][panel_key] = {
                "with_colon": {
                    "min": float(min(x["min"] for x in gs_full_l)),
                    "mean": float(np.mean([x["mean"] for x in gs_full_l])),
                    "max": float(max(x["max"] for x in gs_full_l)),
                    "max_raw": float(max(x["max_raw"] for x in gs_full_l)),
                    "total_capped": int(sum(x["n_capped"] for x in gs_full_l)),
                },
                "post_only": {
                    "min": float(min(x["min"] for x in gs_post_l)),
                    "mean": float(np.mean([x["mean"] for x in gs_post_l])),
                    "max": float(max(x["max"] for x in gs_post_l)),
                    "max_raw": float(max(x["max_raw"] for x in gs_post_l)),
                    "total_capped": int(sum(x["n_capped"] for x in gs_post_l)),
                },
            }
            return specs_full, specs_post, pre_cache, w_full_l, g_full_l, w_post_l, g_post_l

        def _make_const_with_colon_fields(specs_full: list[dict], v_colon: np.ndarray, v_post: np.ndarray) -> list[np.ndarray]:
            out = []
            for sp in specs_full:
                t_post = len(sp["full_ids"]) - int(sp["patch_pos"])
                arr = np.empty((v_colon.shape[0], t_post, v_colon.shape[1]), dtype=np.float32)
                arr[:, 0, :] = v_colon
                arr[:, 1:, :] = v_post[:, None, :]
                out.append(arr)
            return out

        def _run_scoring_panel(panel_key: str, tok_info_p: dict, atlas_p: dict, include_bridge: bool):
            pv = panel_views_map[panel_key]
            specs_full, specs_post, pre_cache, w_full_l, g_full_l, w_post_l, g_post_l = _precompute_panel_cache_and_weights(
                panel_key, tok_info_p, atlas_p
            )
            ones_full_l = [np.ones_like(g) for g in g_full_l]

            # 1. Unpatched baseline
            tm, ts, fm, fs, sp_u, _ = score_specs_single_or_field(
                model, specs_full, None, None, None, device, batch_size
            )
            _store_scores(f"{mkey}__{panel_key}__unpatched", tm, ts, fm, fs, sp_u)

            # 2. Batch-60 exact text-only oracles
            cp = atlas_p["colon_plane"]
            pm = atlas_p["post_mean_plane"]
            oracle_jobs = [
                ("colon_single", specs_full, "add_single", cp["oracle_exact"]),
                ("const_post_only_a0.75", specs_post, "add_stream", (ALPHA_PRIMARY * pm["oracle_exact"]).astype(np.float32)),
                (
                    "const_with_colon_a0.75",
                    specs_full,
                    "add_field",
                    _make_const_with_colon_fields(
                        specs_full,
                        (ALPHA_PRIMARY * cp["oracle_exact"]).astype(np.float32),
                        (ALPHA_PRIMARY * pm["oracle_exact"]).astype(np.float32),
                    ),
                ),
                (
                    "dyn_post_only_a0.75",
                    specs_post,
                    "add_field",
                    [
                        (ALPHA_PRIMARY * g_post_l[ci][None, :, None] * np.einsum("tm,mkd->ktd", w_post_l[ci].astype(np.float64), atlas_p["hc_all"])).astype(np.float32)
                        for ci in range(len(specs_post))
                    ],
                ),
                (
                    "dyn_with_colon_a0.75",
                    specs_full,
                    "add_field",
                    [
                        (ALPHA_PRIMARY * g_full_l[ci][None, :, None] * np.einsum("tm,mkd->ktd", w_full_l[ci].astype(np.float64), atlas_p["hc_all"])).astype(np.float32)
                        for ci in range(len(specs_full))
                    ],
                ),
            ]
            if include_bridge:
                oracle_jobs.extend(
                    [
                        (
                            "raw_ft_a0.5",
                            specs_full,
                            "add_field",
                            [
                                (0.5 * np.einsum("tm,mkd->ktd", w_full_l[ci].astype(np.float64), atlas_p["hc_all"])).astype(np.float32)
                                for ci in range(len(specs_full))
                            ],
                        ),
                        (
                            "dyn_with_colon_a0.5",
                            specs_full,
                            "add_field",
                            [
                                (0.5 * g_full_l[ci][None, :, None] * np.einsum("tm,mkd->ktd", w_full_l[ci].astype(np.float64), atlas_p["hc_all"])).astype(np.float32)
                                for ci in range(len(specs_full))
                            ],
                        ),
                        (
                            "dyn_with_colon_a1.0",
                            specs_full,
                            "add_field",
                            [
                                (1.0 * g_full_l[ci][None, :, None] * np.einsum("tm,mkd->ktd", w_full_l[ci].astype(np.float64), atlas_p["hc_all"])).astype(np.float32)
                                for ci in range(len(specs_full))
                            ],
                        ),
                    ]
                )
            for oname, sp_use, op_m, vec_o in oracle_jobs:
                tm, ts, fm, fs, sp_o, _ = score_specs_single_or_field(
                    model, sp_use, p_cut, op_m, vec_o, device, batch_size, pre_cache
                )
                _store_scores(f"{mkey}__{panel_key}__oracle__{oname}", tm, ts, fm, fs, sp_o)
                mod_meta["oracles"][panel_key].append(oname)

            # 3. Molecular arms
            arm_names: list[str] = []
            buf = {k: [] for k in ("tail_mean", "tail_sum", "full_mean", "full_sum")}

            def _rec(aname: str, tm, ts, fm, fs, mean_nrm: float, ta: float):
                arm_names.append(aname)
                buf["tail_mean"].append(tm)
                buf["tail_sum"].append(ts)
                buf["full_mean"].append(fm)
                buf["full_sum"].append(fs)
                mod_meta["field_norm_diagnostics"][panel_key][aname] = mean_nrm
                print(f"  [{mkey} {panel_key}] {aname:38s} norm={mean_nrm:.3f} ({time.time()-ta:5.1f}s)", flush=True)

            # 3a. Colon single baseline (alpha = 1.0, exact M2D-L17 reference)
            ta = time.time()
            v_col1 = make_delta_vec(pv, "topo_live", cp["y_f3"], cp["basis_f3"], cp["rad"], alpha=1.0)
            tm, ts, fm, fs, _, nrm = score_specs_single_or_field(
                model, specs_full, p_cut, "add_single", v_col1, device, batch_size, pre_cache
            )
            _rec("colon_single__topo_live", tm, ts, fm, fs, nrm, ta)

            # 3b. Dynamic norm-preserving arms first (so const_post_only matches EXACT realized per-(mol,tok) L2 norms!)
            n_cal = len(pv["cal_group"])
            sh_wc = make_sign_flips(f"{mkey}_{panel_key}_dyn_wc", N_SHUFFLE, n_pairs=n_cal)
            sh_po = make_sign_flips(f"{mkey}_{panel_key}_dyn_po", N_SHUFFLE, n_pairs=n_cal)
            u_cache: dict[tuple, np.ndarray] = {}

            def _get_u(mtag: str, swap: bool, sf_tag: str, sf_vec: np.ndarray | None) -> np.ndarray:
                ck = (mtag, swap, sf_tag)
                if ck not in u_cache:
                    u_cache[ck] = np.stack(
                        [make_u_2d(pv, mtag, atlas_p["y_all"][m], sign_flips=sf_vec, swap=swap) for m in range(atlas_p["n_valid"])],
                        axis=0,
                    )
                return u_cache[ck]

            # Primary dyn_post_only (live & label_swap) capturing EXACT realized per-(mol,tok) L2 norms!
            dyn_post_norms: dict[bool, list[np.ndarray]] = {}
            for swap in (False, True):
                ta = time.time()
                aname = "dyn_post_only__topo_live_swap" if swap else "dyn_post_only__topo_live"
                u_all = _get_u("topo_live", swap, "none", None)
                tm, ts, fm, fs, nrm, nrms_list = score_norm_frame_field_molecules(
                    model, specs_post, p_cut, w_post_l, g_post_l, u_all, atlas_p["B_scaled"], ALPHA_PRIMARY,
                    device, batch_size, pre_cache, return_norms=True,
                )
                dyn_post_norms[swap] = nrms_list
                _rec(aname, tm, ts, fm, fs, nrm, ta)

            # Pure colon-coverage toggle: colon_plus_dyn_post (bit-identical post-colon fields + 0.75*colon at t=colon!)
            ta = time.time()
            vc_live = make_delta_vec(pv, "topo_live", cp["y_f3"], cp["basis_f3"], cp["rad"], alpha=ALPHA_PRIMARY, swap=False)
            tm, ts, fm, fs, nrm = score_norm_frame_field_molecules(
                model, specs_full, p_cut, w_post_l, g_post_l, _get_u("topo_live", False, "none", None),
                atlas_p["B_scaled"], ALPHA_PRIMARY, device, batch_size, pre_cache, prepend_colon_vec=vc_live,
            )
            _rec("colon_plus_dyn_post__topo_live", tm, ts, fm, fs, nrm, ta)

            # Exact per-(mol,tok) norm-matched constant controls: const_post_only & const_with_colon
            for swap in (False, True):
                ta = time.time()
                v_pm_raw = make_delta_vec(pv, "topo_live", pm["y_f3"], pm["basis_f3"], pm["rad"], alpha=1.0, swap=swap)
                u_pm_dir = unit_or_zero(v_pm_raw).astype(np.float32)
                tm, ts, fm, fs, nrm, err = score_norm_matched_const_molecules(
                    model, specs_post, p_cut, u_pm_dir, dyn_post_norms[swap], device, batch_size, pre_cache
                )
                aname = "const_post_only__topo_live_swap" if swap else "const_post_only__topo_live"
                mod_meta["norm_match_diagnostics"][panel_key][aname] = err
                _rec(aname, tm, ts, fm, fs, nrm, ta)

            cwc_swaps = (False, True) if include_bridge else (False,)
            for swap in cwc_swaps:
                ta = time.time()
                vc = make_delta_vec(pv, "topo_live", cp["y_f3"], cp["basis_f3"], cp["rad"], alpha=ALPHA_PRIMARY, swap=swap)
                v_pm_raw = make_delta_vec(pv, "topo_live", pm["y_f3"], pm["basis_f3"], pm["rad"], alpha=1.0, swap=swap)
                u_pm_dir = unit_or_zero(v_pm_raw).astype(np.float32)
                tm, ts, fm, fs, nrm, err = score_norm_matched_const_molecules(
                    model, specs_full, p_cut, u_pm_dir, dyn_post_norms[swap], device, batch_size, pre_cache,
                    prepend_colon_vec=vc,
                )
                aname = "const_with_colon__topo_live_swap" if swap else "const_with_colon__topo_live"
                mod_meta["norm_match_diagnostics"][panel_key][aname] = err
                _rec(aname, tm, ts, fm, fs, nrm, ta)

            # Remaining dynamic arms (dyn_post_only shufs/desc, dyn_with_colon primary + nulls, bridge / static_e2e)
            dyn_jobs = []
            if include_bridge:
                dyn_jobs.extend(
                    [
                        (f"dyn_post_only__topo_live_shuf_{i}", "topo_live", specs_post, w_post_l, g_post_l, ALPHA_PRIMARY, False, f"po_{i}", sf)
                        for i, sf in enumerate(sh_po)
                    ]
                )
                dyn_jobs.append(
                    ("dyn_post_only__desc_15d", "desc_15d", specs_post, w_post_l, g_post_l, ALPHA_PRIMARY, False, "none", None)
                )

            # dyn_with_colon (Primary Gates N1/N2 on L16_FRESH and B1/B2 on broader)
            dyn_jobs.extend(
                [
                    ("dyn_with_colon__topo_live", "topo_live", specs_full, w_full_l, g_full_l, ALPHA_PRIMARY, False, "none", None),
                    ("dyn_with_colon__topo_live_swap", "topo_live", specs_full, w_full_l, g_full_l, ALPHA_PRIMARY, True, "none", None),
                    *[
                        (f"dyn_with_colon__topo_live_shuf_{i}", "topo_live", specs_full, w_full_l, g_full_l, ALPHA_PRIMARY, False, f"wc_{i}", sf)
                        for i, sf in enumerate(sh_wc)
                    ],
                    ("dyn_with_colon__desc_15d", "desc_15d", specs_full, w_full_l, g_full_l, ALPHA_PRIMARY, False, "none", None),
                ]
            )
            if include_bridge:
                dyn_jobs.extend(
                    [
                        ("raw_ft_a0.5__topo_live", "topo_live", specs_full, w_full_l, ones_full_l, 0.5, False, "none", None),
                        ("dyn_with_colon_a0.5__topo_live", "topo_live", specs_full, w_full_l, g_full_l, 0.5, False, "none", None),
                        ("dyn_with_colon_a0.5__topo_live_swap", "topo_live", specs_full, w_full_l, g_full_l, 0.5, True, "none", None),
                    ]
                )
            else:
                # End-to-end static spectral baseline on broader panel
                dyn_jobs.append(
                    ("dyn_with_colon__topo_static_e2e", "topo_static_e2e", specs_full, w_full_l, g_full_l, ALPHA_PRIMARY, False, "none", None)
                )

            for aname, mtag, sp_u, wl, gl, af, sw, sft, sfv in dyn_jobs:
                ta = time.time()
                u_all = _get_u(mtag, sw, sft, sfv)
                tm, ts, fm, fs, nrm = score_norm_frame_field_molecules(
                    model, sp_u, p_cut, wl, gl, u_all, atlas_p["B_scaled"], af, device, batch_size, pre_cache
                )
                _rec(aname, tm, ts, fm, fs, nrm, ta)

            for k_suf, k_buf in (("tail_mean_lp", "tail_mean"), ("tail_sum_lp", "tail_sum"), ("full_mean_lp", "full_mean"), ("full_sum_lp", "full_sum")):
                npz_data[f"{mkey}__{panel_key}__{k_suf}"] = np.stack(buf[k_buf], axis=0)
            mod_meta["arms"][panel_key] = arm_names
            pre_cache.clear()
            if device == "cuda":
                torch.cuda.empty_cache()

            # Save u_all tensors needed for free generation before clearing cache!
            fg_idx = pv["fg_pair_idx"]
            fg_u = {
                "topo_live": subset_pair_rows(_get_u("topo_live", False, "none", None), fg_idx),
                "topo_live_swap": subset_pair_rows(_get_u("topo_live", True, "none", None), fg_idx),
                "topo_live_shuf_0": subset_pair_rows(_get_u("topo_live", False, "wc_0", sh_wc[0]), fg_idx),
                "desc_15d": subset_pair_rows(_get_u("desc_15d", False, "none", None), fg_idx),
            }
            u_cache.clear()
            meta["max_tile_copy_spread"] = max_spread_global
            save_outputs(out_dir, npz_data, free_gen_data, meta)
            return fg_u

        # ---- PART 1: L16_FRESH Norm-Preserved Frame Transport & 2x2 Factorial ----
        print(f"[{mkey}] Running Part 1: L16_FRESH norm-preserved & 2x2 routing factorial...", flush=True)
        fg_u_hal = _run_scoring_panel("l16_fresh", tok_hal, atlas_hal, include_bridge=True)

        # ---- PART 2: L18_BROADER Zero-Halogen Multi-Scaffold Panel ----
        print(f"[{mkey}] Running Part 2: L18_BROADER zero-halogen multi-scaffold panel...", flush=True)
        fg_u_broader = _run_scoring_panel("broader", tok_broader, atlas_broader, include_bridge=False)

        # ---- PART 3: Closed-Loop Wording-Blind Free Generation ----
        print(f"[{mkey}] Running Part 3: Closed-loop wording-blind free generation...", flush=True)
        fg_u_by_panel = {"l16_fresh": fg_u_hal, "broader": fg_u_broader}
        fg_tok_by_atlas = {"halogen": tok_hal, "broader": tok_broader}
        fg_arms_by_prompt = {
            "gen_lead_hal": ("unpatched", "oracle_3", "topo_live", "topo_live_swap", "topo_live_shuf_0", "desc_15d"),
            "gen_bare_hal": ("unpatched", "oracle_3", "topo_live", "topo_live_swap"),
            "gen_lead_broader": ("unpatched", "oracle_3", "topo_live", "topo_live_swap", "topo_live_shuf_0"),
        }
        for fg_name, fg_cfg in texts["free_gen_prompts"].items():
            akey = fg_cfg["atlas_key"]
            pkey = fg_cfg["panel"]
            prompt_str = texts[akey]["base_neutral_prefix"] + fg_cfg["lead_suffix"]
            prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
            colon_pos = fg_tok_by_atlas[akey]["pb_len"] - 1
            atlas_use = atlases[akey]
            free_gen_data["models"][mkey][fg_name] = {"prompt": prompt_str, "colon_pos": colon_pos, "arms": {}}
            mod_meta["free_gen_stats"][fg_name] = {}

            for arm_name in fg_arms_by_prompt[fg_name]:
                ta = time.time()
                if arm_name == "unpatched":
                    g_ids, g_txts, g_st = generate_free_closed_loop(
                        model, tok, prompt_ids, colon_pos, p_cut, atlas_use,
                        mode="unpatched", alpha=0.0, tau=TAU_PRIMARY, max_new_tokens=max_new_tokens, device=device, batch_size=batch_size,
                    )
                elif arm_name == "oracle_3":
                    g_ids, g_txts, g_st = generate_free_closed_loop(
                        model, tok, prompt_ids, colon_pos, p_cut, atlas_use,
                        mode="oracle", alpha=ALPHA_PRIMARY, tau=TAU_PRIMARY, max_new_tokens=max_new_tokens, device=device, batch_size=batch_size,
                    )
                else:
                    g_ids, g_txts, g_st = generate_free_closed_loop(
                        model, tok, prompt_ids, colon_pos, p_cut, atlas_use,
                        mode="molecules", u_all=fg_u_by_panel[pkey][arm_name], alpha=ALPHA_PRIMARY, tau=TAU_PRIMARY,
                        max_new_tokens=max_new_tokens, device=device, batch_size=batch_size,
                    )
                npz_data[f"{mkey}__freegen__{fg_name}__{arm_name}"] = g_ids
                free_gen_data["models"][mkey][fg_name]["arms"][arm_name] = g_txts
                mod_meta["free_gen_stats"][fg_name][arm_name] = g_st
                print(
                    f"  [{mkey} FREE_GEN {fg_name}] {arm_name:18s} norm={g_st['mean_field_norm']:.3f} "
                    f"gamma={g_st['mean_gamma']:.2f} ({time.time()-ta:5.1f}s) sample={g_txts[0][:60]!r}",
                    flush=True,
                )

        mod_meta["elapsed_s"] = round(time.time() - t_mod, 2)
        meta["max_tile_copy_spread"] = max_spread_global
        save_outputs(out_dir, npz_data, free_gen_data, meta)
        print(f"[{mkey}] Completed in {mod_meta['elapsed_s']}s", flush=True)

        if model_tok_map is None:
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            if prune_hf_cache_after_model and local_snapshot is not None:
                hub_repo_dir = local_snapshot.parents[1] if len(local_snapshot.parents) >= 2 else None
                if hub_repo_dir is not None and hub_repo_dir.name.startswith("models--"):
                    shutil.rmtree(hub_repo_dir, ignore_errors=True)
                    print(f"[{mkey}] Pruned HF hub cache dir: {hub_repo_dir.name}", flush=True)

    meta["elapsed_s"] = round(time.time() - t0, 2)
    meta["max_tile_copy_spread"] = max_spread_global
    save_outputs(out_dir, npz_data, free_gen_data, meta)
    print(f"\n[M2D-L18] DONE in {meta['elapsed_s']}s | max_tile_copy_spread={max_spread_global:.3e}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--execution-commit", default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--prune-hf-cache-after-model", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args = ap.parse_args()
    run_experiment(
        args.bundle_dir.resolve(),
        args.out_dir.resolve(),
        device=args.device,
        batch_size=args.batch_size,
        execution_commit=args.execution_commit,
        allow_dirty=args.allow_dirty,
        prune_hf_cache_after_model=args.prune_hf_cache_after_model,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()

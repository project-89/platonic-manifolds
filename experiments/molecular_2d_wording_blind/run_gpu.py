"""M2D-L17 GPU runner: Wording-blind full-sentence steering & end-to-end living-vs-static anchors."""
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

SEED = 20261221
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
LAM_DIFF = 0.05  # Exact historical M2D-L13..L16 ridge regularization
DEFAULT_BATCH_SIZE = 60  # Exact divisor of 1,800 (30 tiles) AND 3 (20 oracle copies)
N_SHUFFLE = 4
TAU_PRIMARY = 10.0
ALPHA_CASCADE = 0.5
ALPHA_FIELD_PRIMARY = 0.5
MAX_TILE_SPREAD_TOL = 1e-6


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_sign_flips(tag: str, n_shuf: int, n_pairs: int = 960) -> list[np.ndarray]:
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


def principal_angles_between_planes(
    basis_a: np.ndarray, basis_b: np.ndarray, hc_a: np.ndarray, hc_b: np.ndarray
) -> dict:
    sv = np.linalg.svd(basis_a.T @ basis_b, compute_uv=False)
    sv_c = np.clip(sv, 0.0, 1.0)
    angles_rad = np.arccos(sv_c)
    angles_deg = np.degrees(angles_rad)
    chordal = float(np.sqrt(np.sum(np.sin(angles_rad) ** 2)))
    ua = unit(hc_a)
    ub = unit(hc_b)
    site_cos = [float(np.dot(ua[i], ub[i])) for i in range(3)]
    return {
        "principal_angles_deg": [float(a) for a in angles_deg],
        "cos_principal": [float(c) for c in sv_c],
        "chordal_dist": chordal,
        "site_cos_ortho_meta_para": site_cos,
        "mean_site_cos": float(np.mean(site_cos)),
    }


def standardize_desc(x_ref: np.ndarray, x_other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xr = np.asarray(x_ref, dtype=np.float64)
    xo = np.asarray(x_other, dtype=np.float64)
    mu = xr.mean(axis=0)
    sd = xr.std(axis=0)
    keep = sd > 1e-12
    return (xr[:, keep] - mu[keep]) / sd[keep], (xo[:, keep] - mu[keep]) / sd[keep]


def fit_pair_diff_direction(
    x_l8_pairs: np.ndarray,
    l8_groups: np.ndarray,
    y_f3: np.ndarray,
    mu_mol: np.ndarray,
    x_query: np.ndarray,
    *,
    lam: float = LAM_DIFF,
    sign_flips: np.ndarray | None = None,
    site_perm: np.ndarray | None = None,
    allow_zero_norm: bool = False,
) -> np.ndarray:
    xp = np.asarray(x_l8_pairs, dtype=np.float64).reshape(len(l8_groups), 2, -1)
    dx = xp[:, 0] - xp[:, 1]
    g = np.asarray(l8_groups, dtype=np.int32)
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


def build_l16_mol_views(mol: dict[str, np.ndarray]) -> tuple[dict, np.ndarray]:
    ref_desc_s, l8p_desc_s = standardize_desc(mol["ref_desc"], mol["l8p_desc"])
    _, q16_desc_s = standardize_desc(mol["ref_desc"], mol["q16_desc"])
    views = {
        "topo_live": (
            mol["l8p_topo_live"].astype(np.float64),
            mol["ref_topo_live"].astype(np.float64).mean(axis=0),
            mol["q16_topo_live"].astype(np.float64),
            False,
        ),
        "topo_static_full": (
            mol["l8p_topo_fixed"].astype(np.float64),
            mol["ref_topo_fixed"].astype(np.float64).mean(axis=0),
            mol["q16_topo_fixed"].astype(np.float64),
            False,
        ),
        "topo_static_e2e": (
            mol["l8p_topo_static_e2e"].astype(np.float64),
            mol["ref_topo_static_e2e"].astype(np.float64).mean(axis=0),
            mol["q16_topo_static_e2e"].astype(np.float64),
            False,
        ),
        "desc_15d": (
            l8p_desc_s,
            ref_desc_s.mean(axis=0),
            q16_desc_s,
            True,
        ),
    }
    return views, mol["l16_group"].astype(np.int32)


def make_u_2d(
    mol_views: dict,
    mol_tag: str,
    l8p_group: np.ndarray,
    panel_group: np.ndarray,
    y_f3: np.ndarray,
    *,
    sign_flips: np.ndarray | None = None,
    swap: bool = False,
) -> np.ndarray:
    """Return unit 2D directions (2*n_pairs, 2) in local calibration plane."""
    l8p, mu_m, q_m, allow_zero = mol_views[mol_tag]
    if not swap:
        return fit_pair_diff_direction(
            l8p, l8p_group, y_f3, mu_m, q_m, sign_flips=sign_flips, allow_zero_norm=allow_zero
        ).astype(np.float32)

    out = np.empty((2 * len(panel_group), 2), dtype=np.float32)
    out_p = out.reshape(len(panel_group), 2, 2)
    for g_idx, (a, b) in enumerate(SITES):
        sp = np.array([0, 1, 2], dtype=np.int32)
        sp[a], sp[b] = b, a
        u = fit_pair_diff_direction(
            l8p, l8p_group, y_f3, mu_m, q_m, site_perm=sp, allow_zero_norm=allow_zero
        ).astype(np.float32).reshape(len(panel_group), 2, 2)
        m = panel_group == g_idx
        out_p[m] = u[m]
    return out


def make_delta_vec(
    mol_views: dict,
    mol_tag: str,
    l8p_group: np.ndarray,
    panel_group: np.ndarray,
    y_f3: np.ndarray,
    basis_f3: np.ndarray,
    rad: float,
    *,
    alpha: float = 1.0,
    sign_flips: np.ndarray | None = None,
    swap: bool = False,
) -> np.ndarray:
    u = make_u_2d(mol_views, mol_tag, l8p_group, panel_group, y_f3, sign_flips=sign_flips, swap=swap)
    return (alpha * rad * (u.astype(np.float64) @ basis_f3.T)).astype(np.float32)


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


def extract_last_states(
    model, tok, texts: list[str], layers: tuple[int, ...], device: str
) -> dict[int, np.ndarray]:
    import torch

    d_model = int(model.config.hidden_size)
    out = {L: np.empty((len(texts), d_model), dtype=np.float32) for L in layers}
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for L in layers:
        def _mk(layer_idx: int):
            def _hk(_mod, _args, output):
                h = output[0] if isinstance(output, tuple) else output
                captured[layer_idx] = h.detach()
            return _hk
        hooks.append(model.model.layers[L - 1].register_forward_hook(_mk(L)))

    try:
        with torch.inference_mode():
            for i, text in enumerate(texts):
                ids = tok.encode(text, add_special_tokens=False)
                if not ids:
                    raise ValueError(f"Empty tokenization for {text!r}")
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                attn = torch.ones_like(inp)
                captured.clear()
                _ = model.model(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True)
                for L in layers:
                    out[L][i] = captured[L].float()[0, -1].cpu().numpy()
    finally:
        for hk in hooks:
            hk.remove()
    return out


def extract_seq_states(model, tok, text: str, layer: int, device: str) -> np.ndarray:
    """Return all token states (seq_len, D) at 1-based layer L."""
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
            raise ValueError(f"add_single shape mismatch: {patch_vec.shape} vs {(tensor.shape[0], tensor.shape[2])}")
        out[:, patch_pos, :] = (tensor[:, patch_pos, :].float() + patch_vec.float()).to(tensor.dtype)
    elif op_mode == "add_stream":
        if patch_vec.shape != (tensor.shape[0], tensor.shape[2]):
            raise ValueError(f"add_stream shape mismatch: {patch_vec.shape} vs {(tensor.shape[0], tensor.shape[2])}")
        out[:, patch_pos:, :] = (
            tensor[:, patch_pos:, :].float() + patch_vec[:, None, :].float()
        ).to(tensor.dtype)
    elif op_mode == "add_field":
        t_post = tensor.shape[1] - patch_pos
        if patch_vec.shape != (tensor.shape[0], t_post, tensor.shape[2]):
            raise ValueError(
                f"add_field shape mismatch: {patch_vec.shape} vs {(tensor.shape[0], t_post, tensor.shape[2])}"
            )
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
    model, h_pre, layer_kwargs: dict, min_cut: int, patch_pos: int, interventions: dict[int, tuple[str, object]]
):
    h = h_pre.clone()
    if min_cut in interventions:
        op_mode, patch_vec = interventions[min_cut]
        h = apply_intervention_tensor(h, op_mode, patch_pos, patch_vec)
    for idx in range(min_cut, len(model.model.layers)):
        out = model.model.layers[idx](h, **layer_kwargs)
        h = out[0] if isinstance(out, tuple) else out
        layer_1based = idx + 1
        if layer_1based in interventions:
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

        # Also verify h_pre equals exact output of 1-based layer `layer` on the exact same tokens tensor
        cap_chk = {}
        def _hk_chk(_mod, _args, output):
            cap_chk["h"] = (output[0] if isinstance(output, tuple) else output).detach()
        hk_c = model.model.layers[layer - 1].register_forward_hook(_hk_chk)
        try:
            _ = model.model(input_ids=tokens, attention_mask=mask, use_cache=False, return_dict=True)
        finally:
            hk_c.remove()
        h_pre_vs_hook = _err(h_pre, cap_chk["h"])

        out = {
            "noop_single": _err(h_nat, h_noop_single),
            "noop_stream": _err(h_nat, h_noop_stream),
            "noop_field": _err(h_nat, h_noop_field),
            "tail_vs_full_noop": _err(h_nat, h_tail_noop),
            "tail_vs_full_single_probe": _err(h_full_single, h_tail_single),
            "tail_vs_full_stream_probe": _err(h_full_stream, h_tail_stream),
            "tail_vs_full_field_probe": _err(h_full_field, h_tail_field),
            "h_pre_vs_layer_hook": h_pre_vs_hook,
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


def check_parity_for_cascade(model, tok, neutral_prefix: str, layers: tuple[int, ...], device: str) -> dict:
    import torch

    prefix_ids = tok.encode(neutral_prefix, add_special_tokens=False)
    patch_pos = len(prefix_ids) - 1
    suffix_a = tok.encode(" The two groups occupy adjacent carbons of the ring.", add_special_tokens=False)
    suffix_b = tok.encode(" The two groups occupy opposite carbons of the ring.", add_special_tokens=False)
    m = min(len(suffix_a), len(suffix_b))
    tokens = torch.tensor([prefix_ids + suffix_a[:m], prefix_ids + suffix_b[:m]], dtype=torch.long, device=device)
    mask = torch.ones_like(tokens)
    d_model = int(model.config.hidden_size)
    min_cut = min(layers)

    with torch.inference_mode():
        h_nat = model.model(input_ids=tokens, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
        zeros = torch.zeros((2, d_model), dtype=torch.float32, device=device)
        probe = torch.full((2, d_model), 0.0625, dtype=torch.float32, device=device)

        iv_noop = {L: ("add_single", zeros) for L in layers}
        iv_probe = {L: ("add_single", probe) for L in layers}
        iv_first = {min_cut: ("add_single", probe)}

        h_full_noop = forward_with_layer_interventions(model, tokens, mask, patch_pos, iv_noop)
        h_full_probe = forward_with_layer_interventions(model, tokens, mask, patch_pos, iv_probe)
        h_full_first = forward_with_layer_interventions(model, tokens, mask, patch_pos, iv_first)

        h_pre, kw_pre = capture_pre_cut_state(model, tokens, mask, min_cut)
        h_tail_noop = forward_tail_from_layer(model, h_pre, kw_pre, min_cut, patch_pos, iv_noop)
        h_tail_probe = forward_tail_from_layer(model, h_pre, kw_pre, min_cut, patch_pos, iv_probe)

        def _err(a, b) -> float:
            return float((a.float() - b.float()).abs().max().item())

        out = {
            "noop_cascade": _err(h_nat, h_full_noop),
            "tail_vs_full_cascade_noop": _err(h_nat, h_tail_noop),
            "tail_vs_full_cascade_probe": _err(h_full_probe, h_tail_probe),
            "before_cascade": _err(h_nat[:, :patch_pos], h_full_probe[:, :patch_pos]),
            "cascade_change": _err(h_nat[:, patch_pos:], h_full_probe[:, patch_pos:]),
            "cascade_minus_first_layer": _err(h_full_probe[:, patch_pos:], h_full_first[:, patch_pos:]),
        }

    zero_keys = ("noop_cascade", "tail_vs_full_cascade_noop", "tail_vs_full_cascade_probe", "before_cascade")
    pos_keys = ("cascade_change", "cascade_minus_first_layer")
    if max(out[k] for k in zero_keys) != 0.0 or min(out[k] for k in pos_keys) <= 0.0:
        raise RuntimeError(f"Cascade parity check FAILED for layers={layers}: {out}")
    return out


def verify_and_build_token_specs(tok, texts: dict) -> dict:
    p_base = texts["base_neutral_prefix"]
    pb_ids = tok.encode(p_base, add_special_tokens=False)
    fam_base = texts["base_calibration_prompts"]
    fb_ids_list = [tok.encode(fb, add_special_tokens=False) for fb in fam_base]

    # Verify all 8 generic atlas clauses have ZERO BPE drift on neutral & all 3 familiar prefixes
    atlas_clause_lens = []
    for c in texts["generic_atlas_clauses"]:
        c_ids = tok.encode(c, add_special_tokens=False)
        if not c_ids:
            raise ValueError(f"Empty generic atlas clause: {c!r}")
        if tok.encode(p_base + c, add_special_tokens=False) != pb_ids + c_ids:
            raise ValueError(f"BPE drift on neutral generic atlas clause: {c!r}")
        for ci, fb in enumerate(fam_base):
            if tok.encode(fb + c, add_special_tokens=False) != fb_ids_list[ci] + c_ids:
                raise ValueError(f"BPE drift on fam[{ci}] generic atlas clause: {c!r}")
        atlas_clause_lens.append(len(c_ids))

    b2 = texts["block2_format_b"]
    b3 = texts["block3_branch"]
    b2_specs: list[dict] = []
    b3_specs: list[dict] = []
    b2_slices: dict[str, list[int]] = {}
    b3_set_info: dict[str, dict] = {}
    idx = 0
    for sname in b2["set_order"]:
        full_conts = b2["continuations"][sname]
        b3_entry = b3["sets"][sname]
        stem = b3_entry["stem"]
        stem_pref_ids = tok.encode(p_base + stem, add_special_tokens=False)
        if stem_pref_ids[: len(pb_ids)] != pb_ids:
            raise ValueError(f"BPE drift on Block 3 stem prefix for {sname}")
        stem_ids = stem_pref_ids[len(pb_ids):]
        for ci, fb in enumerate(fam_base):
            if tok.encode(fb + stem, add_special_tokens=False) != fb_ids_list[ci] + stem_ids:
                raise ValueError(f"BPE drift on Block 3 cal prompt {ci} for {sname}")

        full_seqs = []
        for ci, (fc, tail) in enumerate(zip(full_conts, b3_entry["tails"])):
            f_ids = tok.encode(p_base + fc, add_special_tokens=False)
            if f_ids != pb_ids + tok.encode(fc, add_special_tokens=False):
                raise ValueError(f"BPE drift on Block 2 continuation {sname}[{ci}]")
            if f_ids != stem_pref_ids + tok.encode(tail, add_special_tokens=False):
                raise ValueError(f"BPE drift on Block 3 tail split {sname}[{ci}]")
            full_seqs.append(f_ids)
            b2_specs.append(
                {
                    "full_ids": f_ids,
                    "patch_pos": len(pb_ids) - 1,
                    "score_start_tail": len(pb_ids),
                    "score_start_full": len(pb_ids),
                    "set_name": sname,
                }
            )
            b3_specs.append(
                {
                    "full_ids": f_ids,
                    "patch_pos": len(stem_pref_ids) - 1,
                    "score_start_tail": len(stem_pref_ids),
                    "score_start_full": len(pb_ids),
                    "set_name": sname,
                }
            )
        m_len = min(len(s) for s in full_seqs)
        lcp = len(pb_ids)
        while lcp < m_len and len({s[lcp] for s in full_seqs}) == 1:
            lcp += 1
        if lcp != len(stem_pref_ids):
            raise ValueError(f"Block 3 stem mismatch LCP on {sname}: {len(stem_pref_ids)} vs {lcp}")
        b2_slices[sname] = [idx, idx + 3]
        b3_set_info[sname] = {"k_shared": int(len(stem_ids)), "branch_patch_pos": int(len(stem_pref_ids) - 1)}
        idx += 3

    return {
        "pb_len": len(pb_ids),
        "fb_lens": [len(x) for x in fb_ids_list],
        "atlas_clause_lens": atlas_clause_lens,
        "block2": {"specs": b2_specs, "set_slices": b2_slices},
        "block3": {"specs": b3_specs, "set_slices": b2_slices, "set_info": b3_set_info},
    }


def build_generic_frame_atlas(model, tok, texts: dict, tok_info: dict, layer: int, device: str) -> dict:
    """Build strictly wording-blind generic syntactic frame atlas at 1-based layer `layer`."""
    p_base = texts["base_neutral_prefix"]
    fam_base = texts["base_calibration_prompts"]
    pb_len = tok_info["pb_len"]
    fb_lens = tok_info["fb_lens"]

    h_neu_list: list[np.ndarray] = []
    h_fam_list: list[np.ndarray] = []
    tok_labels: list[str] = []
    is_post_colon: list[bool] = []

    # Entry 0: exact colon position
    h_n0 = extract_seq_states(model, tok, p_base, layer, device)[-1]
    h_f0 = np.stack([extract_seq_states(model, tok, fb, layer, device)[-1] for fb in fam_base], axis=0)
    h_neu_list.append(h_n0)
    h_fam_list.append(h_f0)
    tok_labels.append("COLON:::")
    is_post_colon.append(False)

    # Entries 1..M-1: every post-colon token of the 8 strictly disjoint generic clauses
    for ci, clause in enumerate(texts["generic_atlas_clauses"]):
        c_ids = tok.encode(clause, add_special_tokens=False)
        hn = extract_seq_states(model, tok, p_base + clause, layer, device)[pb_len:]
        hfs = [extract_seq_states(model, tok, fb + clause, layer, device)[fb_lens[fi]:] for fi, fb in enumerate(fam_base)]
        assert hn.shape[0] == len(c_ids)
        for ti, tid in enumerate(c_ids):
            h_neu_list.append(hn[ti])
            h_fam_list.append(np.stack([hf[ti] for hf in hfs], axis=0))
            tok_labels.append(f"c{ci}:{ti}:{tok.decode([tid])!r}")
            is_post_colon.append(True)

    h_neu_raw = np.stack(h_neu_list, axis=0).astype(np.float64)  # (M, D)
    h_fam_raw = np.stack(h_fam_list, axis=0).astype(np.float64)  # (M, 3, D)

    # Filter well-conditioned local 2D planes strictly on calibration atlas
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
    keys_unit = unit(h_neu_v - h_neu_mean[None, :])  # (M_v, D)
    is_post_v = np.array([is_post_colon[m] for m in valid_idxs], dtype=bool)
    labels_v = [tok_labels[m] for m in valid_idxs]

    y_all = np.stack(y_list, axis=0).astype(np.float64)  # (M_v, 3, 2)
    basis_all = np.stack(basis_list, axis=0).astype(np.float64)  # (M_v, D, 2)
    rad_all = np.array(rad_list, dtype=np.float64)  # (M_v,)
    hc_all = np.stack(hc_list, axis=0).astype(np.float64)  # (M_v, 3, D)
    # Scaled basis (M_v, 2, D) for fast rank-2 GPU einsum
    B_scaled = (rad_all[:, None, None] * np.transpose(basis_all, (0, 2, 1))).astype(np.float32)

    # Also build post-colon mean plane (ablation control: avoids colon basis with a single constant vector!)
    hc_post_mean = hc_all[is_post_v].mean(axis=0)  # (3, D)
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
        "post_mean_plane": {
            "y_f3": y_pm,
            "basis_f3": basis_pm,
            "rad": rad_post_target,
            "oracle_exact": hc_post_mean_scaled,
        },
    }


def compute_routing_weights(
    h_neu_post: np.ndarray, atlas: dict, tau: float = TAU_PRIMARY
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute centered neutral cosine softmax weights (T_post, M_v) and top-1 weights (T_post, M_v)."""
    q_unit = unit(h_neu_post.astype(np.float64) - atlas["h_neu_mean"][None, :])
    cos_m = q_unit @ atlas["keys_unit"].T  # (T_post, M_v)
    logits = tau * cos_m
    logits = logits - logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits)
    w_soft = (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)
    top_i = np.argmax(cos_m, axis=-1)
    w_nn1 = np.zeros_like(w_soft)
    w_nn1[np.arange(len(top_i)), top_i] = 1.0
    ent = -np.sum(np.where(w_soft > 1e-12, w_soft * np.log(np.maximum(w_soft, 1e-12)), 0.0), axis=-1)
    eff_k = float(np.mean(np.exp(ent)))
    return w_soft, w_nn1, eff_k


def score_specs_single_or_cascade(
    model,
    specs: list[dict],
    min_cut: int | None,
    layer_ops_vecs: dict[int, tuple[str, np.ndarray | list[np.ndarray]]] | None,
    device: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    pre_cache: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Score unpatched, oracle (3-row tiled), or molecular (1,800-row) arms for single layer or cascade."""
    import torch
    import torch.nn.functional as F

    if batch_size <= 0 or batch_size % 3 != 0:
        raise ValueError(f"batch_size must be a positive multiple of 3, got {batch_size}")

    n_c = len(specs)
    if layer_ops_vecs is None:
        mode_kind = "unpatched"
        n_q = 1
        per_layer_cont = None
    else:
        if min_cut is None:
            raise ValueError("min_cut required when layer_ops_vecs is provided")
        per_layer_cont = {}
        n_q = None
        for L, (op, vspec) in layer_ops_vecs.items():
            lst = vspec if isinstance(vspec, list) else [vspec] * n_c
            if len(lst) != n_c:
                raise ValueError(f"Expected {n_c} arrays at layer {L}, got {len(lst)}")
            for a in lst:
                if n_q is None:
                    n_q = int(a.shape[0])
                elif int(a.shape[0]) != n_q:
                    raise ValueError("Inconsistent query counts across layers/continuations")
            per_layer_cont[L] = (op, lst)
        if n_q == 3:
            mode_kind = "oracle"
        elif n_q is not None and n_q % batch_size == 0:
            mode_kind = "molecules"
        else:
            raise ValueError(f"n_q={n_q} must be 3 or exact multiple of batch_size={batch_size}")

    tail_mean = np.empty((n_q, n_c), dtype=np.float32)
    tail_sum = np.empty((n_q, n_c), dtype=np.float32)
    full_mean = np.empty((n_q, n_c), dtype=np.float32)
    full_sum = np.empty((n_q, n_c), dtype=np.float32)
    max_copy_spread = 0.0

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

            cache_key = (int(min_cut), tuple(full_ids), int(batch_size))
            if pre_cache is not None and cache_key in pre_cache:
                h_pre, kw_pre = pre_cache[cache_key]
            else:
                inp_b = base_ids.unsqueeze(0).expand(batch_size, -1)
                attn_b = torch.ones_like(inp_b)
                h_pre, kw_pre = capture_pre_cut_state(model, inp_b, attn_b, int(min_cut))
                if pre_cache is not None:
                    pre_cache[cache_key] = (h_pre, kw_pre)

            if mode_kind == "oracle":
                reps = batch_size // 3
                iv = {}
                for L, (op, lst) in per_layer_cont.items():
                    arr = lst[ci]
                    tile_dims = (reps, 1) if arr.ndim == 2 else (reps, 1, 1)
                    iv[L] = (op, torch.tensor(np.tile(arr, tile_dims), dtype=torch.float32, device=device))
                h_last = forward_tail_from_layer(model, h_pre, kw_pre, int(min_cut), patch_pos, iv)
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
                for s0 in range(0, n_q, batch_size):
                    s1 = s0 + batch_size
                    iv = {
                        L: (op, torch.tensor(lst[ci][s0:s1], dtype=torch.float32, device=device))
                        for L, (op, lst) in per_layer_cont.items()
                    }
                    h_last = forward_tail_from_layer(model, h_pre, kw_pre, int(min_cut), patch_pos, iv)
                    tm, ts, fm, fs = _eval_tile(h_last)
                    tail_mean[s0:s1, ci], tail_sum[s0:s1, ci] = tm, ts
                    full_mean[s0:s1, ci], full_sum[s0:s1, ci] = fm, fs

    return tail_mean, tail_sum, full_mean, full_sum, max_copy_spread


def score_frame_field_molecules(
    model,
    specs: list[dict],
    layer: int,
    w_by_cont: list[np.ndarray],
    u_all: np.ndarray,
    B_scaled: np.ndarray,
    alpha: float,
    device: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    pre_cache: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact rank-2 GPU evaluation of wording-blind frame-field transport across all 1,800 molecules."""
    import torch
    import torch.nn.functional as F

    n_c = len(specs)
    n_q = int(u_all.shape[1])
    if n_q % batch_size != 0:
        raise ValueError(f"n_q={n_q} must be exact multiple of batch_size={batch_size}")

    u_t = torch.tensor(u_all, dtype=torch.float32, device=device)  # (M_v, n_q, 2)
    B_t = torch.tensor(B_scaled, dtype=torch.float32, device=device)  # (M_v, 2, D)

    tail_mean = np.empty((n_q, n_c), dtype=np.float32)
    tail_sum = np.empty((n_q, n_c), dtype=np.float32)
    full_mean = np.empty((n_q, n_c), dtype=np.float32)
    full_sum = np.empty((n_q, n_c), dtype=np.float32)
    norm_ratios = []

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

            W_t = torch.tensor(w_by_cont[ci], dtype=torch.float32, device=device)  # (T_post, M_v)

            for s0 in range(0, n_q, batch_size):
                s1 = s0 + batch_size
                # Exact transported field: (B, T_post, D)
                field_b = alpha * torch.einsum("tm,mbk,mkd->btd", W_t, u_t[:, s0:s1, :], B_t)
                if s0 == 0:
                    norm_ratios.append(float(field_b.norm(dim=-1).mean().item()))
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

    return tail_mean, tail_sum, full_mean, full_sum, float(np.mean(norm_ratios))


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
            ["git", "-C", str(root), "status", "--porcelain", "experiments/molecular_2d_wording_blind"],
            text=True,
        ).strip()
    )
    return commit, (code_dirty or exp_dirty)


def save_outputs(out_dir: Path, npz_data: dict[str, np.ndarray], meta: dict) -> None:
    tmp_npz = out_dir / "part_wording_blind.tmp.npz"
    final_npz = out_dir / "part_wording_blind.npz"
    np.savez_compressed(tmp_npz, **npz_data)
    tmp_npz.replace(final_npz)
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
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    exec_commit, exec_dirty = resolve_execution_commit(execution_commit)
    if exec_dirty and not allow_dirty:
        raise RuntimeError("Refusing to run M2D-L17 from dirty git checkout. Commit first or pass --allow-dirty.")

    manifest = json.loads((bundle_dir / "manifest.json").read_bytes())
    for name, expected in manifest.items():
        if digest(bundle_dir / name) != expected:
            raise ValueError(f"Bundle integrity failure on {name}")
    lock = json.loads((bundle_dir / "lock.json").read_bytes())
    texts = json.loads((bundle_dir / "texts.json").read_bytes())
    mol = dict(np.load(bundle_dir / "molecular_l17.npz"))
    l8p_group = mol["l8p_group"].astype(np.int32)
    mol_views, l16_group = build_l16_mol_views(mol)
    if 2 * len(l16_group) % batch_size != 0 or batch_size % 3 != 0:
        raise ValueError(f"batch_size={batch_size} incompatible with L16_FRESH ({2*len(l16_group)} rows)")

    npz_data: dict[str, np.ndarray] = {}
    max_spread_global = 0.0

    def _store(prefix: str, tm, ts, fm, fs, spread: float = 0.0):
        nonlocal max_spread_global
        if spread > max_spread_global:
            max_spread_global = spread
        npz_data[f"{prefix}__tail_mean_lp"] = tm
        npz_data[f"{prefix}__tail_sum_lp"] = ts
        npz_data[f"{prefix}__full_mean_lp"] = fm
        npz_data[f"{prefix}__full_sum_lp"] = fs

    meta: dict = {
        "experiment": "M2D-L17",
        "tier": lock["tier"],
        "seed": SEED,
        "lam_diff": LAM_DIFF,
        "tau_primary": TAU_PRIMARY,
        "alpha_cascade": ALPHA_CASCADE,
        "alpha_field_primary": ALPHA_FIELD_PRIMARY,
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
        {
            "mkey": "qwen",
            "primary_cut": 21,
            "diag_cut": 11,
            "cascade_primary": (9, 13, 17, 21),
            "cascade_early": (7, 11, 15, 19),
            "oracle_depths": (4, 7, 11, 14, 18, 21, 24),
        },
        {
            "mkey": "olmo2",
            "primary_cut": 24,
            "diag_cut": 12,
            "cascade_primary": (10, 14, 18, 22),
            "cascade_early": (8, 12, 16, 20),
            "oracle_depths": (4, 8, 12, 16, 20, 24, 28),
        },
    ]

    for cfg in model_configs:
        mkey = cfg["mkey"]
        p_cut = cfg["primary_cut"]
        d_cut = cfg["diag_cut"]
        casc_p = cfg["cascade_primary"]
        casc_e = cfg["cascade_early"]
        all_colon_layers = tuple(sorted(set(cfg["oracle_depths"]) | set(casc_p) | set(casc_e)))
        t_mod = time.time()
        print(f"\n==================== M2D-L17 MODEL: {mkey} (primary=cut{p_cut}, cascade={casc_p}) ====================", flush=True)

        local_snapshot: Path | None = None
        if model_tok_map is None:
            import torch
            torch.manual_seed(SEED)
            torch.set_grad_enabled(False)
            model, tok, local_snapshot = load_checkpoint(lock["models"][mkey], device)
        else:
            model, tok = model_tok_map[mkey]

        tok_info = verify_and_build_token_specs(tok, texts)
        print(f"[{mkey}] Tokenization verified (pb_len={tok_info['pb_len']}, atlas_clauses={len(tok_info['atlas_clause_lens'])})", flush=True)

        # Preflight exact 0.0 parity on EVERY active layer and BOTH cascades
        parity = {
            f"cut{L}": check_parity_for_layer(model, tok, texts["base_neutral_prefix"], L, device)
            for L in all_colon_layers
        }
        for clayers in (casc_p, casc_e):
            parity[f"cascade_{'_'.join(map(str, clayers))}"] = check_parity_for_cascade(
                model, tok, texts["base_neutral_prefix"], clayers, device
            )
        print(
            f"[{mkey}] All {len(all_colon_layers)} layer + 2 cascade preflight parity checks PASS (exact 0.0)!",
            flush=True,
        )

        # Extract colon calibration planes across all oracle & cascade depths
        b2_cal_prompts = texts["block2_format_b"]["calibration_prompts"]
        colon_states = extract_last_states(model, tok, b2_cal_prompts, all_colon_layers, device)
        colon_planes = {}
        for L in all_colon_layers:
            h3 = colon_states[L]
            y_f3, mu_f3, basis_f3, rad, svals = pca_plane_3(h3)
            hc = h3.astype(np.float64) - mu_f3[None, :]
            colon_planes[L] = {
                "h3": h3, "hc": hc, "y_f3": y_f3, "mu_f3": mu_f3,
                "basis_f3": basis_f3, "rad": rad, "svals": svals,
                "oracle_exact": hc.astype(np.float32),
            }

        # Extract Block 3 branch calibration planes at primary 75% depth (for W5/W6 & geometric angle check)
        b3_set_order = texts["block3_branch"]["set_order"]
        unique_b3: list[str] = []
        p2i: dict[str, int] = {}
        b3_idxs = {}
        for s in b3_set_order:
            idxs = []
            for p in texts["block3_branch"]["sets"][s]["calibration_prompts"]:
                if p not in p2i:
                    p2i[p] = len(unique_b3)
                    unique_b3.append(p)
                idxs.append(p2i[p])
            b3_idxs[s] = idxs
        b3_states_all = extract_last_states(model, tok, unique_b3, (p_cut,), device)[p_cut]
        b3_planes = {}
        for s in b3_set_order:
            h3 = b3_states_all[b3_idxs[s]]
            y_f3, mu_f3, basis_f3, rad, svals = pca_plane_3(h3)
            hc = h3.astype(np.float64) - mu_f3[None, :]
            b3_planes[s] = {
                "h3": h3, "hc": hc, "y_f3": y_f3, "mu_f3": mu_f3,
                "basis_f3": basis_f3, "rad": rad, "svals": svals,
                "oracle_exact": hc.astype(np.float32),
            }

        # Build strictly wording-blind generic syntactic frame atlas at primary 75% depth
        atlas = build_generic_frame_atlas(model, tok, texts, tok_info, p_cut, device)
        print(
            f"[{mkey} cut{p_cut}] Built generic frame atlas: {atlas['n_valid']}/{atlas['n_raw']} valid entries "
            f"({atlas['n_post_valid']} post-colon), mean_rad={atlas['rad_all'].mean():.3f}",
            flush=True,
        )

        # Unpatched baselines (once per model, batch_size=60)
        b2_specs = tok_info["block2"]["specs"]
        b3_specs = tok_info["block3"]["specs"]
        _store(f"{mkey}__block2__unpatched", *score_specs_single_or_cascade(model, b2_specs, None, None, device, batch_size))
        _store(f"{mkey}__block3__unpatched", *score_specs_single_or_cascade(model, b3_specs, None, None, device, batch_size))
        b23_unp_diff = float(
            np.max(np.abs(npz_data[f"{mkey}__block2__unpatched__full_mean_lp"] - npz_data[f"{mkey}__block3__unpatched__full_mean_lp"]))
        )
        if b23_unp_diff > 1e-6:
            raise RuntimeError(f"[{mkey}] Block 2 vs Block 3 unpatched full_mean_lp mismatch: {b23_unp_diff}")

        # Pre-cache layer p_cut neutral hidden states for all 30 test continuations & compute wording-blind routing weights!
        pre_cache_p: dict = {}
        w_soft_list: list[np.ndarray] = []
        w_nn1_list: list[np.ndarray] = []
        eff_ks: list[float] = []
        h_neu_post_by_cont: list[np.ndarray] = []
        import torch
        with torch.inference_mode():
            for sp in b2_specs:
                full_ids = sp["full_ids"]
                patch_pos = int(sp["patch_pos"])
                base_ids = torch.tensor(full_ids, dtype=torch.long, device=device)
                inp_b = base_ids.unsqueeze(0).expand(batch_size, -1)
                attn_b = torch.ones_like(inp_b)
                h_pre, kw_pre = capture_pre_cut_state(model, inp_b, attn_b, p_cut)
                pre_cache_p[(p_cut, tuple(full_ids), batch_size)] = (h_pre, kw_pre)
                h_neu_post = h_pre[0, patch_pos:, :].float().cpu().numpy()
                h_neu_post_by_cont.append(h_neu_post)
                ws, wn, ek = compute_routing_weights(h_neu_post, atlas, tau=TAU_PRIMARY)
                w_soft_list.append(ws)
                w_nn1_list.append(wn)
                eff_ks.append(ek)

        # Geometric diagnostic: does wording-blind frame_transport align with true branch planes on a1..b4?
        frame_vs_branch_angles = {}
        pb_colon_pos = tok_info["pb_len"] - 1
        for s in b3_set_order:
            c0 = tok_info["block2"]["set_slices"][s][0]
            bpos = tok_info["block3"]["set_info"][s]["branch_patch_pos"]
            rel_idx = bpos - pb_colon_pos
            w_b = w_soft_list[c0][rel_idx]
            hc_pred = np.einsum("m,mkd->kd", w_b.astype(np.float64), atlas["hc_all"])
            _, _, basis_pred, rad_pred, _ = pca_plane_3(hc_pred)
            ang_field = principal_angles_between_planes(basis_pred, b3_planes[s]["basis_f3"], hc_pred, b3_planes[s]["hc"])
            ang_colon = principal_angles_between_planes(
                colon_planes[p_cut]["basis_f3"], b3_planes[s]["basis_f3"], colon_planes[p_cut]["hc"], b3_planes[s]["hc"]
            )
            top3 = np.argsort(w_b)[-3:][::-1]
            frame_vs_branch_angles[s] = {
                "colon_vs_branch": ang_colon,
                "field_vs_branch": ang_field,
                "field_pred_rad": rad_pred,
                "branch_true_rad": b3_planes[s]["rad"],
                "top3_atlas_matches": [[atlas["labels"][int(i)], float(w_b[int(i)])] for i in top3],
            }
            print(
                f"  [{mkey} cut{p_cut} geom] {s:8s}: colon_ang={[round(x,1) for x in ang_colon['principal_angles_deg']]} "
                f"-> field_ang={[round(x,1) for x in ang_field['principal_angles_deg']]} "
                f"(cos {ang_colon['mean_site_cos']:+.2f} -> {ang_field['mean_site_cos']:+.2f})",
                flush=True,
            )

        mod_meta: dict = {
            "repo": lock["models"][mkey]["repo"],
            "revision": lock["models"][mkey]["revision"],
            "primary_cut": p_cut,
            "diag_cut": d_cut,
            "cascade_primary": list(casc_p),
            "cascade_early": list(casc_e),
            "oracle_depths": list(cfg["oracle_depths"]),
            "parity": parity,
            "atlas_stats": {
                "n_raw": atlas["n_raw"],
                "n_valid": atlas["n_valid"],
                "n_post_valid": atlas["n_post_valid"],
                "mean_rad": float(atlas["rad_all"].mean()),
                "mean_eff_neighbors_tau10": float(np.mean(eff_ks)),
            },
            "frame_vs_branch_angles": frame_vs_branch_angles,
            "token_info": {
                "pb_len": tok_info["pb_len"],
                "block2_set_slices": tok_info["block2"]["set_slices"],
                "block3_set_slices": tok_info["block3"]["set_slices"],
                "block3_set_info": tok_info["block3"]["set_info"],
                "block2_vs_block3_unpatched_full_diff": b23_unp_diff,
            },
            "oracles": [],
            "arms": {"block2_wording_blind": [], "block3_branch_ref": []},
            "field_norm_diagnostics": {},
        }
        meta["models"][mkey] = mod_meta

        # ---- 1. ALL BATCH-60 TEXT-ONLY EXACT ORACLES ----
        print(f"[{mkey}] Running batch-60 exact text-only oracles (7-depth sweep + cascades + transport + branch)...", flush=True)
        for L in cfg["oracle_depths"]:
            oname = f"colon_single_cut{L}"
            pc = pre_cache_p if L == p_cut else None
            _store(
                f"{mkey}__oracle__{oname}",
                *score_specs_single_or_cascade(model, b2_specs, L, {L: ("add_single", colon_planes[L]["oracle_exact"])}, device, batch_size, pc),
            )
            mod_meta["oracles"].append(oname)

        for cname, clayers in (("cascade_early", casc_e), ("cascade_primary", casc_p)):
            for alpha_c in (0.5, 1.0):
                oname = f"{cname}_a{alpha_c:.1f}"
                iv = {L: ("add_single", (alpha_c * colon_planes[L]["oracle_exact"]).astype(np.float32)) for L in clayers}
                _store(
                    f"{mkey}__oracle__{oname}",
                    *score_specs_single_or_cascade(model, b2_specs, min(clayers), iv, device, batch_size, None),
                )
                mod_meta["oracles"].append(oname)

        # Post-colon generic_mean_stream oracles (patch_pos = colon + 1)
        b2_post_specs = [{**sp, "patch_pos": int(sp["patch_pos"]) + 1} for sp in b2_specs]
        for alpha_m in (0.5, 1.0):
            oname = f"generic_mean_stream_a{alpha_m:.1f}"
            ov = (alpha_m * atlas["post_mean_plane"]["oracle_exact"]).astype(np.float32)
            _store(
                f"{mkey}__oracle__{oname}",
                *score_specs_single_or_cascade(model, b2_post_specs, p_cut, {p_cut: ("add_stream", ov)}, device, batch_size, pre_cache_p),
            )
            mod_meta["oracles"].append(oname)

        # Frame-field parallel transport oracles
        for oname, w_list, alpha_f in (
            ("frame_transport_a0.5", w_soft_list, 0.5),
            ("frame_transport_a1.0", w_soft_list, 1.0),
            ("frame_transport_nn1_a0.5", w_nn1_list, 0.5),
        ):
            field_oracles = [
                (alpha_f * np.einsum("tm,mkd->ktd", w_list[ci].astype(np.float64), atlas["hc_all"])).astype(np.float32)
                for ci in range(len(b2_specs))
            ]
            _store(
                f"{mkey}__oracle__{oname}",
                *score_specs_single_or_cascade(model, b2_specs, p_cut, {p_cut: ("add_field", field_oracles)}, device, batch_size, pre_cache_p),
            )
            mod_meta["oracles"].append(oname)

        # Block 3 branch-aligned oracle at primary cut
        b3_oracle_vecs = [b3_planes[sp["set_name"]]["oracle_exact"] for sp in b3_specs]
        _store(
            f"{mkey}__oracle__block3_branch_single",
            *score_specs_single_or_cascade(model, b3_specs, p_cut, {p_cut: ("add_single", b3_oracle_vecs)}, device, batch_size, pre_cache_p),
        )
        mod_meta["oracles"].append("block3_branch_single")
        meta["max_tile_copy_spread"] = max_spread_global
        save_outputs(out_dir, npz_data, meta)

        # ---- 2. MOLECULAR ARMS AT FAST PRIMARY 75% DEPTH (colon baseline, frame_transport, generic_mean_stream, Block 3 W5/W6) ----
        b2_arm_names: list[str] = []
        b2_buf = {k: [] for k in ("tail_mean", "tail_sum", "full_mean", "full_sum")}

        def _append_b2(aname: str, tm, ts, fm, fs, t_start: float):
            b2_arm_names.append(aname)
            b2_buf["tail_mean"].append(tm)
            b2_buf["tail_sum"].append(ts)
            b2_buf["full_mean"].append(fm)
            b2_buf["full_sum"].append(fs)
            print(f"  [{mkey} B2] {aname:40s} {time.time() - t_start:5.1f}s", flush=True)

        # 2a. Colon single baseline at primary cut (for matched full_mean_lp comparison)
        ta = time.time()
        vec_col = make_delta_vec(
            mol_views, "topo_live", l8p_group, l16_group,
            colon_planes[p_cut]["y_f3"], colon_planes[p_cut]["basis_f3"], colon_planes[p_cut]["rad"],
        )
        tm, ts, fm, fs, _ = score_specs_single_or_cascade(
            model, b2_specs, p_cut, {p_cut: ("add_single", vec_col)}, device, batch_size, pre_cache_p
        )
        _append_b2("colon_single__topo_live", tm, ts, fm, fs, ta)

        # 2b. Primary wording-blind frame_transport (tau=10.0, alpha=0.5) + diagnostics
        sh_field = make_sign_flips(f"{mkey}_frame_transport", N_SHUFFLE, n_pairs=len(l8p_group))
        field_sched = [
            ("frame_transport__topo_live", "topo_live", w_soft_list, ALPHA_FIELD_PRIMARY, False, None),
            ("frame_transport__topo_live_swap", "topo_live", w_soft_list, ALPHA_FIELD_PRIMARY, True, None),
            *[(f"frame_transport__topo_live_shuf_{i}", "topo_live", w_soft_list, ALPHA_FIELD_PRIMARY, False, sf) for i, sf in enumerate(sh_field)],
            ("frame_transport__desc_15d", "desc_15d", w_soft_list, ALPHA_FIELD_PRIMARY, False, None),
            ("frame_transport__topo_static_e2e", "topo_static_e2e", w_soft_list, ALPHA_FIELD_PRIMARY, False, None),
            ("frame_transport_a1.0__topo_live", "topo_live", w_soft_list, 1.0, False, None),
            ("frame_transport_a1.0__topo_live_swap", "topo_live", w_soft_list, 1.0, True, None),
            ("frame_transport_nn1__topo_live", "topo_live", w_nn1_list, ALPHA_FIELD_PRIMARY, False, None),
        ]
        for aname, mtag, w_list, alpha_f, swap, sf in field_sched:
            ta = time.time()
            u_all = np.stack(
                [
                    make_u_2d(mol_views, mtag, l8p_group, l16_group, atlas["y_all"][m], sign_flips=sf, swap=swap)
                    for m in range(atlas["n_valid"])
                ],
                axis=0,
            )  # (M_v, 1800, 2)
            tm, ts, fm, fs, mean_nrm = score_frame_field_molecules(
                model, b2_specs, p_cut, w_list, u_all, atlas["B_scaled"], alpha_f, device, batch_size, pre_cache_p
            )
            mod_meta["field_norm_diagnostics"][aname] = mean_nrm
            _append_b2(aname, tm, ts, fm, fs, ta)

        # 2c. Ablation control: generic_mean_stream (post-colon constant mean vector, alpha=0.5)
        pm = atlas["post_mean_plane"]
        for aname, swap in (("generic_mean_stream__topo_live", False), ("generic_mean_stream__topo_live_swap", True)):
            ta = time.time()
            vec_pm = make_delta_vec(
                mol_views, "topo_live", l8p_group, l16_group, pm["y_f3"], pm["basis_f3"], pm["rad"], alpha=0.5, swap=swap
            )
            tm, ts, fm, fs, _ = score_specs_single_or_cascade(
                model, b2_post_specs, p_cut, {p_cut: ("add_stream", vec_pm)}, device, batch_size, pre_cache_p
            )
            _append_b2(aname, tm, ts, fm, fs, ta)

        # 2d. Block 3 branch-aligned end-to-end Living vs Static anchor test (W5 / W6, reuses pre_cache_p!)
        b3_arm_names: list[str] = []
        b3_buf = {k: [] for k in ("tail_mean", "tail_sum", "full_mean", "full_sum")}
        b3_sched = [
            ("topo_live__branch_single", "topo_live", False),
            ("topo_static_e2e__branch_single", "topo_static_e2e", False),
            ("topo_static_e2e__branch_single_swap", "topo_static_e2e", True),
            ("topo_static_full__branch_single", "topo_static_full", False),
        ]
        for aname, mtag, swap in b3_sched:
            ta = time.time()
            set_vecs = {
                sn: make_delta_vec(
                    mol_views, mtag, l8p_group, l16_group,
                    b3_planes[sn]["y_f3"], b3_planes[sn]["basis_f3"], b3_planes[sn]["rad"], swap=swap,
                )
                for sn in b3_set_order
            }
            per_cont = [set_vecs[sp["set_name"]] for sp in b3_specs]
            tm, ts, fm, fs, _ = score_specs_single_or_cascade(
                model, b3_specs, p_cut, {p_cut: ("add_single", per_cont)}, device, batch_size, pre_cache_p
            )
            b3_arm_names.append(aname)
            b3_buf["tail_mean"].append(tm)
            b3_buf["tail_sum"].append(ts)
            b3_buf["full_mean"].append(fm)
            b3_buf["full_sum"].append(fs)
            print(f"  [{mkey} B3] {aname:40s} {time.time() - ta:5.1f}s", flush=True)
        for k_suf, k_buf in (("tail_mean_lp", "tail_mean"), ("tail_sum_lp", "tail_sum"), ("full_mean_lp", "full_mean"), ("full_sum_lp", "full_sum")):
            npz_data[f"{mkey}__block3_branch_ref__{k_suf}"] = np.stack(b3_buf[k_buf], axis=0)
        mod_meta["arms"]["block3_branch_ref"] = b3_arm_names
        pre_cache_p.clear()
        if device == "cuda":
            torch.cuda.empty_cache()

        # Checkpoint progress after fast primary cut!
        for k_suf, k_buf in (("tail_mean_lp", "tail_mean"), ("tail_sum_lp", "tail_sum"), ("full_mean_lp", "full_mean"), ("full_sum_lp", "full_sum")):
            npz_data[f"{mkey}__block2_wording_blind__{k_suf}"] = np.stack(b2_buf[k_buf], axis=0)
        mod_meta["arms"]["block2_wording_blind"] = list(b2_arm_names)
        save_outputs(out_dir, npz_data, meta)

        # ---- 3. MULTI-LAYER COLON CASCADE (W1 / W3, zero post-colon edits!) ----
        pre_cache_c: dict = {}
        sh_casc = make_sign_flips(f"{mkey}_colon_cascade", N_SHUFFLE, n_pairs=len(l8p_group))
        casc_sched = [
            ("colon_cascade__topo_live", "topo_live", False, None),
            ("colon_cascade__topo_live_swap", "topo_live", True, None),
            *[(f"colon_cascade__topo_live_shuf_{i}", "topo_live", False, sf) for i, sf in enumerate(sh_casc)],
            ("colon_cascade__desc_15d", "desc_15d", False, None),
        ]
        for aname, mtag, swap, sf in casc_sched:
            ta = time.time()
            iv = {
                L: (
                    "add_single",
                    make_delta_vec(
                        mol_views, mtag, l8p_group, l16_group,
                        colon_planes[L]["y_f3"], colon_planes[L]["basis_f3"], colon_planes[L]["rad"],
                        alpha=ALPHA_CASCADE, sign_flips=sf, swap=swap,
                    ),
                )
                for L in casc_p
            }
            tm, ts, fm, fs, _ = score_specs_single_or_cascade(
                model, b2_specs, min(casc_p), iv, device, batch_size, pre_cache_c
            )
            _append_b2(aname, tm, ts, fm, fs, ta)
        pre_cache_c.clear()
        if device == "cuda":
            torch.cuda.empty_cache()

        # ---- 4. EARLY-MID SINGLE-LAYER COLON DIAGNOSTIC (cut11 Qwen / cut12 OLMo-2) ----
        pre_cache_d: dict = {}
        for aname, swap in ((f"colon_single_cut{d_cut}__topo_live", False), (f"colon_single_cut{d_cut}__topo_live_swap", True)):
            ta = time.time()
            vec_d = make_delta_vec(
                mol_views, "topo_live", l8p_group, l16_group,
                colon_planes[d_cut]["y_f3"], colon_planes[d_cut]["basis_f3"], colon_planes[d_cut]["rad"], swap=swap,
            )
            tm, ts, fm, fs, _ = score_specs_single_or_cascade(
                model, b2_specs, d_cut, {d_cut: ("add_single", vec_d)}, device, batch_size, pre_cache_d
            )
            _append_b2(aname, tm, ts, fm, fs, ta)
        pre_cache_d.clear()

        for k_suf, k_buf in (("tail_mean_lp", "tail_mean"), ("tail_sum_lp", "tail_sum"), ("full_mean_lp", "full_mean"), ("full_sum_lp", "full_sum")):
            npz_data[f"{mkey}__block2_wording_blind__{k_suf}"] = np.stack(b2_buf[k_buf], axis=0)
        mod_meta["arms"]["block2_wording_blind"] = b2_arm_names
        mod_meta["elapsed_s"] = round(time.time() - t_mod, 2)
        meta["max_tile_copy_spread"] = max_spread_global
        save_outputs(out_dir, npz_data, meta)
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
    save_outputs(out_dir, npz_data, meta)
    print(f"\n[M2D-L17] DONE in {meta['elapsed_s']}s | max_tile_copy_spread={max_spread_global:.3e}", flush=True)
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
    args = ap.parse_args()
    run_experiment(
        args.bundle_dir.resolve(),
        args.out_dir.resolve(),
        device=args.device,
        batch_size=args.batch_size,
        execution_commit=args.execution_commit,
        allow_dirty=args.allow_dirty,
        prune_hf_cache_after_model=args.prune_hf_cache_after_model,
    )


if __name__ == "__main__":
    main()

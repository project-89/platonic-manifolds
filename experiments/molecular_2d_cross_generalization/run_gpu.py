"""M2D-L16 GPU runner: Fresh unseen panel & cross-family (Qwen2.5-7B + OLMo-2-7B) causal steering."""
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

SEED = 20261220
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
LAM_DIFF = 0.05  # Exact historical M2D-L13/L14/L15 ridge regularization
DEFAULT_BATCH_SIZE = 60  # Exact divisor of 1,800 (30 tiles) AND 3 (20 oracle copies)
N_SHUFFLE_PRIMARY = 4
N_SHUFFLE_SECONDARY = 2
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
    """Exact 2D subspace principal angles (degrees), chordal distance, and centered 3-site cosines."""
    sv = np.linalg.svd(basis_a.T @ basis_b, compute_uv=False)
    sv_c = np.clip(sv, 0.0, 1.0)
    angles_rad = np.arccos(sv_c)
    angles_deg = np.degrees(angles_rad)
    chordal = float(np.sqrt(np.sum(np.sin(angles_rad) ** 2)))
    # Direct cosine similarity of each centered site vector (ortho, meta, para) across positions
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


def build_panel_mol_views(mol: dict[str, np.ndarray], panel: str) -> tuple[dict, np.ndarray]:
    """Return (mol_views, panel_group) for panel in ('l16', 'l9'), always calibrated on frozen L8."""
    q_pref = "q16" if panel == "l16" else "q9"
    g_key = "l16_group" if panel == "l16" else "l9_group"
    ref_desc_s, l8p_desc_s = standardize_desc(mol["ref_desc"], mol["l8p_desc"])
    _, q_desc_s = standardize_desc(mol["ref_desc"], mol[f"{q_pref}_desc"])
    views = {
        "topo_live": (
            mol["l8p_topo_live"].astype(np.float64),
            mol["ref_topo_live"].astype(np.float64).mean(axis=0),
            mol[f"{q_pref}_topo_live"].astype(np.float64),
            False,
        ),
        "topo_static_full": (
            mol["l8p_topo_fixed"].astype(np.float64),
            mol["ref_topo_fixed"].astype(np.float64).mean(axis=0),
            mol[f"{q_pref}_topo_fixed"].astype(np.float64),
            False,
        ),
        "desc_15d": (
            l8p_desc_s,
            ref_desc_s.mean(axis=0),
            q_desc_s,
            True,
        ),
    }
    return views, mol[g_key].astype(np.int32)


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
    l8p, mu_m, q_m, allow_zero = mol_views[mol_tag]
    d_model = basis_f3.shape[0]
    if not swap:
        u = fit_pair_diff_direction(
            l8p, l8p_group, y_f3, mu_m, q_m, sign_flips=sign_flips, allow_zero_norm=allow_zero
        )
        return (alpha * rad * (u @ basis_f3.T)).astype(np.float32)

    out = np.empty((2 * len(panel_group), d_model), dtype=np.float32)
    out_p = out.reshape(len(panel_group), 2, d_model)
    for g_idx, (a, b) in enumerate(SITES):
        sp = np.array([0, 1, 2], dtype=np.int32)
        sp[a], sp[b] = b, a
        u = fit_pair_diff_direction(
            l8p, l8p_group, y_f3, mu_m, q_m, site_perm=sp, allow_zero_norm=allow_zero
        )
        delta = (alpha * rad * (u @ basis_f3.T)).astype(np.float32).reshape(len(panel_group), 2, d_model)
        m = panel_group == g_idx
        out_p[m] = delta[m]
    return out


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


def apply_intervention_tensor(tensor, op_mode: str, patch_pos: int, patch_vec):
    if patch_vec.shape != (tensor.shape[0], tensor.shape[2]):
        raise ValueError(f"Patch shape mismatch: {patch_vec.shape} vs {(tensor.shape[0], tensor.shape[2])}")
    if patch_pos < 0 or patch_pos >= tensor.shape[1]:
        raise ValueError(f"patch_pos {patch_pos} out of range for seq_len {tensor.shape[1]}")
    out = tensor.clone()
    if op_mode == "add_single":
        out[:, patch_pos, :] = (tensor[:, patch_pos, :].float() + patch_vec.float()).to(tensor.dtype)
    elif op_mode == "add_stream":
        out[:, patch_pos:, :] = (
            tensor[:, patch_pos:, :].float() + patch_vec[:, None, :].float()
        ).to(tensor.dtype)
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
    suffix_a = tok.encode(" in this aromatic ring, adjacent carbons on the ring.", add_special_tokens=False)
    suffix_b = tok.encode(" in this aromatic ring, opposite carbons across the ring.", add_special_tokens=False)
    m = min(len(suffix_a), len(suffix_b))
    tokens = torch.tensor([prefix_ids + suffix_a[:m], prefix_ids + suffix_b[:m]], dtype=torch.long, device=device)
    mask = torch.ones_like(tokens)
    d_model = int(model.config.hidden_size)

    with torch.inference_mode():
        h_nat = model.model(input_ids=tokens, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
        ref_logits = model(input_ids=tokens, attention_mask=mask, use_cache=False, return_dict=True).logits

        zeros = torch.zeros((2, d_model), dtype=torch.float32, device=device)
        probe = torch.full((2, d_model), 0.125, dtype=torch.float32, device=device)

        h_noop_single = forward_with_layer_interventions(model, tokens, mask, patch_pos, {layer: ("add_single", zeros)})
        h_noop_stream = forward_with_layer_interventions(model, tokens, mask, patch_pos, {layer: ("add_stream", zeros)})
        h_full_single = forward_with_layer_interventions(model, tokens, mask, patch_pos, {layer: ("add_single", probe)})
        h_full_stream = forward_with_layer_interventions(model, tokens, mask, patch_pos, {layer: ("add_stream", probe)})

        h_pre, kw_pre = capture_pre_cut_state(model, tokens, mask, layer)
        h_tail_noop = forward_tail_from_layer(model, h_pre, kw_pre, layer, patch_pos, {layer: ("add_single", zeros)})
        h_tail_single = forward_tail_from_layer(model, h_pre, kw_pre, layer, patch_pos, {layer: ("add_single", probe)})
        h_tail_stream = forward_tail_from_layer(model, h_pre, kw_pre, layer, patch_pos, {layer: ("add_stream", probe)})

        def _err(a, b) -> float:
            return float((a.float() - b.float()).abs().max().item())

        out = {
            "noop_single": _err(h_nat, h_noop_single),
            "noop_stream": _err(h_nat, h_noop_stream),
            "tail_vs_full_noop": _err(h_nat, h_tail_noop),
            "tail_vs_full_single_probe": _err(h_full_single, h_tail_single),
            "tail_vs_full_stream_probe": _err(h_full_stream, h_tail_stream),
            "prefix": _err(h_nat[0, : len(prefix_ids)], h_nat[1, : len(prefix_ids)]),
            "before_single": _err(h_nat[:, :patch_pos], h_full_single[:, :patch_pos]),
            "before_stream": _err(h_nat[:, :patch_pos], h_full_stream[:, :patch_pos]),
            "single_change": _err(h_nat[:, patch_pos:], h_full_single[:, patch_pos:]),
            "stream_change": _err(h_nat[:, patch_pos:], h_full_stream[:, patch_pos:]),
            "stream_minus_single_post": _err(h_full_stream[:, patch_pos + 1 :], h_full_single[:, patch_pos + 1 :]),
            "head": _err(model.lm_head(h_nat), ref_logits),
        }

    zero_keys = (
        "noop_single", "noop_stream", "tail_vs_full_noop",
        "tail_vs_full_single_probe", "tail_vs_full_stream_probe",
        "prefix", "before_single", "before_stream", "head",
    )
    pos_keys = ("single_change", "stream_change", "stream_minus_single_post")
    if max(out[k] for k in zero_keys) != 0.0 or min(out[k] for k in pos_keys) <= 0.0:
        raise RuntimeError(f"Parity check FAILED for layer={layer}: {out}")
    return out


def score_specs(
    model,
    specs: list[dict],
    layer: int | None,
    op_mode: str | None,
    vecs_spec: np.ndarray | list[np.ndarray] | None,
    device: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    pre_cache: dict[tuple[int, tuple[int, ...], int], tuple] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    import torch
    import torch.nn.functional as F

    if batch_size <= 0 or batch_size % 3 != 0:
        raise ValueError(f"batch_size must be a positive multiple of 3, got {batch_size}")

    n_c = len(specs)
    if vecs_spec is None:
        mode_kind = "unpatched"
        n_q = 1
        per_cont = None
    else:
        per_cont = vecs_spec if isinstance(vecs_spec, list) else [vecs_spec] * n_c
        if len(per_cont) != n_c:
            raise ValueError(f"Expected {n_c} vector arrays, got {len(per_cont)}")
        n_q = int(per_cont[0].shape[0])
        for arr in per_cont:
            if int(arr.shape[0]) != n_q:
                raise ValueError("Inconsistent query counts across continuations")
        if n_q == 3:
            mode_kind = "oracle"
        elif n_q % batch_size == 0:
            mode_kind = "molecules"
        else:
            raise ValueError(f"n_q={n_q} must be 3 or an exact multiple of batch_size={batch_size}")
        if layer is None or op_mode is None:
            raise ValueError("layer and op_mode required when vecs_spec is provided")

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
                    raise RuntimeError(f"Unpatched tile spread {max_copy_spread} exceeds {MAX_TILE_SPREAD_TOL}")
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

            arr = per_cont[ci]
            if mode_kind == "oracle":
                reps = batch_size // 3
                tiled = np.tile(arr, (reps, 1))
                vec_t = torch.tensor(tiled, dtype=torch.float32, device=device)
                h_last = forward_tail_from_layer(
                    model, h_pre, kw_pre, int(layer), patch_pos, {int(layer): (op_mode, vec_t)}
                )
                tm, ts, fm, fs = _eval_tile(h_last)
                for a in (tm, ts, fm, fs):
                    r = a.reshape(reps, 3)
                    spread = float(np.max(np.abs(r - r[0:1])))
                    if spread > max_copy_spread:
                        max_copy_spread = spread
                if max_copy_spread > MAX_TILE_SPREAD_TOL:
                    raise RuntimeError(f"Oracle tile spread {max_copy_spread} exceeds {MAX_TILE_SPREAD_TOL}")
                tail_mean[:, ci], tail_sum[:, ci], full_mean[:, ci], full_sum[:, ci] = tm[:3], ts[:3], fm[:3], fs[:3]
            else:
                for s0 in range(0, n_q, batch_size):
                    s1 = s0 + batch_size
                    vec_t = torch.tensor(arr[s0:s1], dtype=torch.float32, device=device)
                    h_last = forward_tail_from_layer(
                        model, h_pre, kw_pre, int(layer), patch_pos, {int(layer): (op_mode, vec_t)}
                    )
                    tm, ts, fm, fs = _eval_tile(h_last)
                    tail_mean[s0:s1, ci], tail_sum[s0:s1, ci] = tm, ts
                    full_mean[s0:s1, ci], full_sum[s0:s1, ci] = fm, fs

    return tail_mean, tail_sum, full_mean, full_sum, max_copy_spread


def verify_and_build_token_specs(tok, texts: dict) -> dict:
    p_base = texts["base_neutral_prefix"]
    pb_ids = tok.encode(p_base, add_special_tokens=False)
    fam_base = texts["base_calibration_prompts"]
    fb_ids_list = [tok.encode(fb, add_special_tokens=False) for fb in fam_base]

    b1 = texts["block1_decay"]
    u10_ids = tok.encode(b1["shared_stem"], add_special_tokens=False)
    if len(u10_ids) != 10:
        raise ValueError(f"Expected exact 10-token Block 1 shared stem, got {len(u10_ids)}")
    full_pref_ids = tok.encode(b1["full_prefix"], add_special_tokens=False)
    if full_pref_ids != pb_ids + u10_ids:
        raise ValueError("BPE boundary drift on Block 1 full_prefix")

    b1_patch_pos_by_k: dict[int, int] = {}
    for k in b1["k_values"]:
        keep = 10 - int(k)
        sub_str = b1["stem_prefix_by_k"][str(k)]
        if tok.encode(p_base + sub_str, add_special_tokens=False) != pb_ids + u10_ids[:keep]:
            raise ValueError(f"BPE drift on Block 1 neutral prefix at K={k}")
        for ci, fb in enumerate(fam_base):
            if tok.encode(fb + sub_str, add_special_tokens=False) != fb_ids_list[ci] + u10_ids[:keep]:
                raise ValueError(f"BPE drift on Block 1 cal prompt {ci} at K={k}")
        b1_patch_pos_by_k[int(k)] = len(pb_ids) + keep - 1

    b1_cont_base: list[dict] = []
    b1_slices: dict[str, list[int]] = {}
    idx = 0
    for sname in b1["set_order"]:
        sents = b1["continuations"][sname]
        c_ids_list = [tok.encode(s, add_special_tokens=False) for s in sents]
        if len({ci[0] for ci in c_ids_list}) != 3:
            raise ValueError(f"Block 1 set {sname} does not branch strictly at token 0")
        b1_slices[sname] = [idx, idx + 3]
        for s, c_ids in zip(sents, c_ids_list):
            f_ids = tok.encode(b1["full_prefix"] + s, add_special_tokens=False)
            if f_ids != full_pref_ids + c_ids:
                raise ValueError(f"BPE drift on Block 1 continuation {sname}: {s!r}")
            b1_cont_base.append(
                {"full_ids": f_ids, "score_start_tail": len(full_pref_ids), "score_start_full": len(pb_ids)}
            )
            idx += 1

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
                {"full_ids": f_ids, "patch_pos": len(pb_ids) - 1, "score_start_tail": len(pb_ids), "score_start_full": len(pb_ids)}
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
        b3_set_info[sname] = {"k_shared": int(len(stem_ids))}
        idx += 3

    return {
        "pb_len": len(pb_ids),
        "block1": {"patch_pos_by_k": b1_patch_pos_by_k, "cont_base": b1_cont_base, "set_slices": b1_slices},
        "block2": {"specs": b2_specs, "set_slices": b2_slices},
        "block3": {"specs": b3_specs, "set_slices": b2_slices, "set_info": b3_set_info},
    }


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
            ["git", "-C", str(root), "status", "--porcelain", "experiments/molecular_2d_cross_generalization"],
            text=True,
        ).strip()
    )
    return commit, (code_dirty or exp_dirty)


def save_outputs(out_dir: Path, npz_data: dict[str, np.ndarray], meta: dict) -> None:
    tmp_npz = out_dir / "part_cross_gen.tmp.npz"
    final_npz = out_dir / "part_cross_gen.npz"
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
        raise RuntimeError("Refusing to run M2D-L16 from dirty git checkout. Commit first or pass --allow-dirty.")

    manifest = json.loads((bundle_dir / "manifest.json").read_bytes())
    for name, expected in manifest.items():
        if digest(bundle_dir / name) != expected:
            raise ValueError(f"Bundle integrity failure on {name}")
    lock = json.loads((bundle_dir / "lock.json").read_bytes())
    texts = json.loads((bundle_dir / "texts.json").read_bytes())
    mol = dict(np.load(bundle_dir / "molecular_l16.npz"))
    l8p_group = mol["l8p_group"].astype(np.int32)

    panel_views = {}
    panel_groups = {}
    for pname in ("l16", "l9"):
        views, pg = build_panel_mol_views(mol, pname)
        if 2 * len(pg) % batch_size != 0 or batch_size % 3 != 0:
            raise ValueError(f"batch_size={batch_size} incompatible with panel {pname} ({2*len(pg)} rows)")
        panel_views[pname] = views
        panel_groups[pname] = pg

    npz_data: dict[str, np.ndarray] = {}
    max_spread_global = 0.0

    def _store(prefix: str, tm, ts, fm, fs, spread: float):
        nonlocal max_spread_global
        if spread > max_spread_global:
            max_spread_global = spread
        npz_data[f"{prefix}__tail_mean_lp"] = tm
        npz_data[f"{prefix}__tail_sum_lp"] = ts
        npz_data[f"{prefix}__full_mean_lp"] = fm
        npz_data[f"{prefix}__full_sum_lp"] = fs

    meta: dict = {
        "experiment": "M2D-L16",
        "tier": lock["tier"],
        "seed": SEED,
        "lam_diff": LAM_DIFF,
        "batch_size": batch_size,
        "device": device,
        "precision": "bfloat16" if device == "cuda" else "float32_or_mock",
        "bundle_lock": lock,
        "execution_commit": exec_commit,
        "execution_dirty": exec_dirty,
        "run_gpu_sha256": digest(Path(__file__).resolve()),
        "models": {},
    }

    model_plan = [
        ("qwen", (21,)),
        ("olmo2", (24, 20)),
    ]

    for mkey, layers in model_plan:
        t_mod = time.time()
        print(f"\n==================== M2D-L16 MODEL: {mkey} (layers={layers}) ====================", flush=True)
        local_snapshot: Path | None = None
        if model_tok_map is None:
            import torch
            torch.manual_seed(SEED)
            torch.set_grad_enabled(False)
            model, tok, local_snapshot = load_checkpoint(lock["models"][mkey], device)
        else:
            model, tok = model_tok_map[mkey]

        tok_info = verify_and_build_token_specs(tok, texts)
        print(f"[{mkey}] Tokenization verified (pb_len={tok_info['pb_len']})", flush=True)

        parity = {}
        for L in layers:
            parity[f"cut{L}"] = check_parity_for_layer(model, tok, texts["base_neutral_prefix"], L, device)
            print(f"[{mkey}] Parity PASS cut{L}: {parity[f'cut{L}']}", flush=True)

        # Extract all unique familiar calibration prompts across Blocks 1, 2, 3
        unique_cal: list[str] = []
        p2i: dict[str, int] = {}

        def _reg(ps: list[str]) -> list[int]:
            out = []
            for p in ps:
                if p not in p2i:
                    p2i[p] = len(unique_cal)
                    unique_cal.append(p)
                out.append(p2i[p])
            return out

        b1_cal_idxs = {
            int(k): _reg(texts["block1_decay"]["calibration_prompts_by_k"][str(k)])
            for k in texts["block1_decay"]["k_values"]
        }
        b2_cal_idxs = _reg(texts["block2_format_b"]["calibration_prompts"])
        b3_cal_idxs = {
            s: _reg(texts["block3_branch"]["sets"][s]["calibration_prompts"])
            for s in texts["block3_branch"]["set_order"]
        }
        cal_states_all = extract_last_states(model, tok, unique_cal, layers, device)

        def _plane(L: int, idxs: list[int]) -> dict:
            h3 = cal_states_all[L][idxs]
            y_f3, mu_f3, basis_f3, rad, svals = pca_plane_3(h3)
            hc = h3.astype(np.float64) - mu_f3[None, :]
            return {
                "h3": h3, "hc": hc, "y_f3": y_f3, "mu_f3": mu_f3,
                "basis_f3": basis_f3, "rad": rad, "svals": svals,
                "oracle_exact": hc.astype(np.float32),
            }

        planes_b1 = {L: {k: _plane(L, b1_cal_idxs[k]) for k in b1_cal_idxs} for L in layers}
        planes_b2 = {L: _plane(L, b2_cal_idxs) for L in layers}
        planes_b3 = {L: {s: _plane(L, b3_cal_idxs[s]) for s in b3_cal_idxs} for L in layers}

        # Directly measure inter-plane principal angles (closes M2D-L15 Astra P1-1!)
        plane_angles = {}
        cal_geom = {}
        for L in layers:
            ct = f"cut{L}"
            cal_geom[ct] = {
                "block1": {str(k): {"rad": planes_b1[L][k]["rad"], "svals": planes_b1[L][k]["svals"]} for k in planes_b1[L]},
                "block2": {"rad": planes_b2[L]["rad"], "svals": planes_b2[L]["svals"]},
                "block3": {s: {"rad": planes_b3[L][s]["rad"], "svals": planes_b3[L][s]["svals"]} for s in planes_b3[L]},
            }
            p0 = planes_b1[L][0]
            p_col = planes_b2[L]
            plane_angles[ct] = {
                "block1_k0_vs_k": {
                    str(k): principal_angles_between_planes(
                        p0["basis_f3"], planes_b1[L][k]["basis_f3"], p0["hc"], planes_b1[L][k]["hc"]
                    )
                    for k in (1, 3, 6, 10)
                },
                "block3_stem_vs_colon": {
                    s: principal_angles_between_planes(
                        planes_b3[L][s]["basis_f3"], p_col["basis_f3"], planes_b3[L][s]["hc"], p_col["hc"]
                    )
                    for s in texts["block3_branch"]["set_order"]
                },
            }
            ang010 = plane_angles[ct]["block1_k0_vs_k"]["10"]["principal_angles_deg"]
            print(f"[{mkey} {ct}] Principal angles K=0 vs K=10: {[round(a, 2) for a in ang010]} deg", flush=True)

        # Unpatched baselines (once per model, batch_size=60)
        b1_k0_specs = [{**c, "patch_pos": tok_info["block1"]["patch_pos_by_k"][0]} for c in tok_info["block1"]["cont_base"]]
        _store(f"{mkey}__block1__unpatched", *score_specs(model, b1_k0_specs, None, None, None, device, batch_size))
        _store(f"{mkey}__block2__unpatched", *score_specs(model, tok_info["block2"]["specs"], None, None, None, device, batch_size))
        _store(f"{mkey}__block3__unpatched", *score_specs(model, tok_info["block3"]["specs"], None, None, None, device, batch_size))
        b23_unp_diff = float(
            np.max(np.abs(npz_data[f"{mkey}__block2__unpatched__full_mean_lp"] - npz_data[f"{mkey}__block3__unpatched__full_mean_lp"]))
        )
        if b23_unp_diff > 1e-6:
            raise RuntimeError(f"[{mkey}] Block 2 vs Block 3 unpatched full_mean_lp mismatch: {b23_unp_diff}")

        mod_meta = {
            "repo": lock["models"][mkey]["repo"],
            "revision": lock["models"][mkey]["revision"],
            "layers": list(layers),
            "parity": parity,
            "cal_geom": cal_geom,
            "plane_angles": plane_angles,
            "token_info": {
                "pb_len": tok_info["pb_len"],
                "block1_patch_pos_by_k": {str(k): v for k, v in tok_info["block1"]["patch_pos_by_k"].items()},
                "block1_set_slices": tok_info["block1"]["set_slices"],
                "block2_set_slices": tok_info["block2"]["set_slices"],
                "block3_set_slices": tok_info["block3"]["set_slices"],
                "block3_set_info": tok_info["block3"]["set_info"],
                "block2_vs_block3_unpatched_full_diff": b23_unp_diff,
            },
            "oracles": {},
            "arms": {},
        }
        meta["models"][mkey] = mod_meta

        def _b1_specs(k_val: int) -> list[dict]:
            pp = tok_info["block1"]["patch_pos_by_k"][k_val]
            return [{**c, "patch_pos": pp} for c in tok_info["block1"]["cont_base"]]

        for L in layers:
            ct = f"cut{L}"
            pre_cache: dict = {}
            mod_meta["oracles"][ct] = {"block1": [], "block2": [], "block3": []}
            mod_meta["arms"][ct] = {}

            # --- BLOCK 1 ---
            if (mkey == "qwen" and L == 21) or (mkey == "olmo2" and L == 24):
                # Block 1 Oracles
                for kv in (0, 1, 3, 6, 10):
                    sp_k = _b1_specs(kv)
                    ov = planes_b1[L][kv]["oracle_exact"]
                    _store(f"{mkey}__block1__{ct}__oracle_k{kv}__single", *score_specs(model, sp_k, L, "add_single", ov, device, batch_size, pre_cache))
                    mod_meta["oracles"][ct]["block1"].append(f"k{kv}__single")
                    if mkey == "olmo2" or kv in (0, 10):
                        _store(f"{mkey}__block1__{ct}__oracle_k{kv}__stream_a1.0", *score_specs(model, sp_k, L, "add_stream", ov, device, batch_size, pre_cache))
                        mod_meta["oracles"][ct]["block1"].append(f"k{kv}__stream_a1.0")
                _store(
                    f"{mkey}__block1__{ct}__oracle_cross_k10_at_k0",
                    *score_specs(model, _b1_specs(0), L, "add_single", planes_b1[L][10]["oracle_exact"], device, batch_size, pre_cache),
                )
                mod_meta["oracles"][ct]["block1"].append("cross_k10_at_k0")
                _store(
                    f"{mkey}__block1__{ct}__oracle_cross_k0_at_k10",
                    *score_specs(model, _b1_specs(10), L, "add_single", planes_b1[L][0]["oracle_exact"], device, batch_size, pre_cache),
                )
                mod_meta["oracles"][ct]["block1"].append("cross_k0_at_k10")
                if mkey == "olmo2":
                    for kv in (1, 3, 6):
                        _store(
                            f"{mkey}__block1__{ct}__oracle_fixed_k0_at_k{kv}",
                            *score_specs(model, _b1_specs(kv), L, "add_single", planes_b1[L][0]["oracle_exact"], device, batch_size, pre_cache),
                        )
                        mod_meta["oracles"][ct]["block1"].append(f"fixed_k0_at_k{kv}")

                # Block 1 L16_FRESH Molecular Arms
                sh_k0 = make_sign_flips(f"{mkey}_{ct}_l16_b1_k0", N_SHUFFLE_PRIMARY, n_pairs=len(l8p_group))
                b1_sched = [
                    ("k0__topo_live__single", 0, 0, "add_single", "topo_live", 1.0, False, None),
                    ("k0__topo_live__single_swap", 0, 0, "add_single", "topo_live", 1.0, True, None),
                    *[(f"k0__topo_live__single_shuf_{i}", 0, 0, "add_single", "topo_live", 1.0, False, sf) for i, sf in enumerate(sh_k0)],
                    ("k0__topo_static_full__single", 0, 0, "add_single", "topo_static_full", 1.0, False, None),
                    ("k0__desc_15d__single", 0, 0, "add_single", "desc_15d", 1.0, False, None),
                    ("k0__topo_live__stream_a1.0", 0, 0, "add_stream", "topo_live", 1.0, False, None),
                    ("k0__topo_live__stream_a1.0_swap", 0, 0, "add_stream", "topo_live", 1.0, True, None),
                ]
                mid_ks = (1,) if mkey == "qwen" else (1, 3, 6)
                for kv in mid_ks:
                    b1_sched.extend([
                        (f"k{kv}__topo_live__single", kv, kv, "add_single", "topo_live", 1.0, False, None),
                        (f"fixed_k0_at_k{kv}__topo_live__single", 0, kv, "add_single", "topo_live", 1.0, False, None),
                    ])
                b1_sched.extend([
                    ("k10__topo_live__single", 10, 10, "add_single", "topo_live", 1.0, False, None),
                    ("k10__topo_live__single_swap", 10, 10, "add_single", "topo_live", 1.0, True, None),
                    ("k10__topo_live__stream_a1.0", 10, 10, "add_stream", "topo_live", 1.0, False, None),
                    ("k10__topo_live__stream_a1.0_swap", 10, 10, "add_stream", "topo_live", 1.0, True, None),
                ])
                if mkey == "olmo2":
                    sh_k10 = make_sign_flips(f"{mkey}_{ct}_l16_b1_k10_stream", N_SHUFFLE_PRIMARY, n_pairs=len(l8p_group))
                    b1_sched.extend([
                        *[(f"k10__topo_live__stream_a1.0_shuf_{i}", 10, 10, "add_stream", "topo_live", 1.0, False, sf) for i, sf in enumerate(sh_k10)],
                        ("k10__desc_15d__stream_a1.0", 10, 10, "add_stream", "desc_15d", 1.0, False, None),
                    ])
                b1_sched.extend([
                    ("cross_k10_at_k0__topo_live__single", 10, 0, "add_single", "topo_live", 1.0, False, None),
                    ("cross_k10_at_k0__topo_live__single_swap", 10, 0, "add_single", "topo_live", 1.0, True, None),
                    ("cross_k0_at_k10__topo_live__single", 0, 10, "add_single", "topo_live", 1.0, False, None),
                    ("cross_k0_at_k10__topo_live__single_swap", 0, 10, "add_single", "topo_live", 1.0, True, None),
                ])

                b1_names = []
                b1_buf = {k: [] for k in ("tail_mean", "tail_sum", "full_mean", "full_sum")}
                for aname, ck, ik, op, mtag, alpha, swap, sf in b1_sched:
                    ta = time.time()
                    pl = planes_b1[L][ck]
                    vec = make_delta_vec(
                        panel_views["l16"], mtag, l8p_group, panel_groups["l16"],
                        pl["y_f3"], pl["basis_f3"], pl["rad"], alpha=alpha, sign_flips=sf, swap=swap,
                    )
                    tm, ts, fm, fs, _ = score_specs(model, _b1_specs(ik), L, op, vec, device, batch_size, pre_cache)
                    b1_names.append(aname)
                    b1_buf["tail_mean"].append(tm)
                    b1_buf["tail_sum"].append(ts)
                    b1_buf["full_mean"].append(fm)
                    b1_buf["full_sum"].append(fs)
                    print(f"  [{mkey} {ct} l16 B1] {aname:38s} {time.time() - ta:5.1f}s", flush=True)
                for k_suf, k_buf in (("tail_mean_lp", "tail_mean"), ("tail_sum_lp", "tail_sum"), ("full_mean_lp", "full_mean"), ("full_sum_lp", "full_sum")):
                    npz_data[f"{mkey}__l16__block1__{ct}__{k_suf}"] = np.stack(b1_buf[k_buf], axis=0)
                mod_meta["arms"][ct]["l16__block1"] = b1_names
                meta["max_tile_copy_spread"] = max_spread_global
                save_outputs(out_dir, npz_data, meta)
                pre_cache.clear()
            else:
                # olmo2 cut20 secondary: just Block 1 K=0 oracle
                _store(
                    f"{mkey}__block1__{ct}__oracle_k0__single",
                    *score_specs(model, _b1_specs(0), L, "add_single", planes_b1[L][0]["oracle_exact"], device, batch_size, pre_cache),
                )
                mod_meta["oracles"][ct]["block1"].append("k0__single")
                pre_cache.clear()

            # --- BLOCK 2 (Format B colon baseline + olmo2 stream) ---
            pl2 = planes_b2[L]
            if (mkey == "qwen" and L == 21) or (mkey == "olmo2" and L == 24):
                _store(
                    f"{mkey}__block2__{ct}__oracle_single",
                    *score_specs(model, tok_info["block2"]["specs"], L, "add_single", pl2["oracle_exact"], device, batch_size, pre_cache),
                )
                mod_meta["oracles"][ct]["block2"].append("single")
                if mkey == "olmo2":
                    _store(
                        f"{mkey}__block2__{ct}__oracle_stream_a0.5",
                        *score_specs(model, tok_info["block2"]["specs"], L, "add_stream", (0.5 * pl2["oracle_exact"]).astype(np.float32), device, batch_size, pre_cache),
                    )
                    mod_meta["oracles"][ct]["block2"].append("stream_a0.5")
                _store(
                    f"{mkey}__block2__{ct}__oracle_stream_a1.0",
                    *score_specs(model, tok_info["block2"]["specs"], L, "add_stream", pl2["oracle_exact"], device, batch_size, pre_cache),
                )
                mod_meta["oracles"][ct]["block2"].append("stream_a1.0")

                b2_panels = [("l16", [("topo_live__single", "add_single", "topo_live", 1.0, False)])]
                if mkey == "olmo2":
                    b2_panels = [
                        (
                            "l16",
                            [
                                ("topo_live__single", "add_single", "topo_live", 1.0, False),
                                ("topo_live__stream_a1.0", "add_stream", "topo_live", 1.0, False),
                                ("topo_live__stream_a1.0_swap", "add_stream", "topo_live", 1.0, True),
                            ],
                        ),
                        ("l9", [("topo_live__single", "add_single", "topo_live", 1.0, False)]),
                    ]

                for pname, b2_sched in b2_panels:
                    b2_names = []
                    b2_buf = {k: [] for k in ("tail_mean", "tail_sum", "full_mean", "full_sum")}
                    for aname, op, mtag, alpha, swap in b2_sched:
                        ta = time.time()
                        vec = make_delta_vec(
                            panel_views[pname], mtag, l8p_group, panel_groups[pname],
                            pl2["y_f3"], pl2["basis_f3"], pl2["rad"], alpha=alpha, swap=swap,
                        )
                        tm, ts, fm, fs, _ = score_specs(model, tok_info["block2"]["specs"], L, op, vec, device, batch_size, pre_cache)
                        b2_names.append(aname)
                        b2_buf["tail_mean"].append(tm)
                        b2_buf["tail_sum"].append(ts)
                        b2_buf["full_mean"].append(fm)
                        b2_buf["full_sum"].append(fs)
                        print(f"  [{mkey} {ct} {pname} B2] {aname:38s} {time.time() - ta:5.1f}s", flush=True)
                    for k_suf, k_buf in (("tail_mean_lp", "tail_mean"), ("tail_sum_lp", "tail_sum"), ("full_mean_lp", "full_mean"), ("full_sum_lp", "full_sum")):
                        npz_data[f"{mkey}__{pname}__block2__{ct}__{k_suf}"] = np.stack(b2_buf[k_buf], axis=0)
                    mod_meta["arms"][ct][f"{pname}__block2"] = b2_names
                    meta["max_tile_copy_spread"] = max_spread_global
                    save_outputs(out_dir, npz_data, meta)

            # --- BLOCK 3 (Set-level branch-aligned a1..b4; reuses Block 2 pre_cache!) ---
            b3_specs = tok_info["block3"]["specs"]
            b3_oracle_vecs = [planes_b3[L][sp["set_name"]]["oracle_exact"] for sp in b3_specs]
            _store(
                f"{mkey}__block3__{ct}__oracle_branch_single",
                *score_specs(model, b3_specs, L, "add_single", b3_oracle_vecs, device, batch_size, pre_cache),
            )
            mod_meta["oracles"][ct]["block3"].append("branch_single")

            b3_panels = ["l16"] if (mkey == "qwen" or L == 20) else ["l16", "l9"]
            for pname in b3_panels:
                if L == 20:
                    sh_b3 = make_sign_flips(f"{mkey}_{ct}_{pname}_b3", N_SHUFFLE_SECONDARY, n_pairs=len(l8p_group))
                    b3_sched = [
                        ("topo_live__branch_single", "topo_live", False, None),
                        ("topo_live__branch_single_swap", "topo_live", True, None),
                        *[(f"topo_live__branch_single_shuf_{i}", "topo_live", False, sf) for i, sf in enumerate(sh_b3)],
                        ("desc_15d__branch_single", "desc_15d", False, None),
                    ]
                else:
                    sh_b3 = make_sign_flips(f"{mkey}_{ct}_{pname}_b3", N_SHUFFLE_PRIMARY, n_pairs=len(l8p_group))
                    b3_sched = [
                        ("topo_live__branch_single", "topo_live", False, None),
                        ("topo_live__branch_single_swap", "topo_live", True, None),
                        *[(f"topo_live__branch_single_shuf_{i}", "topo_live", False, sf) for i, sf in enumerate(sh_b3)],
                        ("topo_static_full__branch_single", "topo_static_full", False, None),
                        ("desc_15d__branch_single", "desc_15d", False, None),
                    ]
                b3_names = []
                b3_buf = {k: [] for k in ("tail_mean", "tail_sum", "full_mean", "full_sum")}
                for aname, mtag, swap, sf in b3_sched:
                    ta = time.time()
                    set_vecs = {
                        sname: make_delta_vec(
                            panel_views[pname], mtag, l8p_group, panel_groups[pname],
                            planes_b3[L][sname]["y_f3"], planes_b3[L][sname]["basis_f3"], planes_b3[L][sname]["rad"],
                            alpha=1.0, sign_flips=sf, swap=swap,
                        )
                        for sname in texts["block3_branch"]["set_order"]
                    }
                    per_cont = [set_vecs[sp["set_name"]] for sp in b3_specs]
                    tm, ts, fm, fs, _ = score_specs(model, b3_specs, L, "add_single", per_cont, device, batch_size, pre_cache)
                    b3_names.append(aname)
                    b3_buf["tail_mean"].append(tm)
                    b3_buf["tail_sum"].append(ts)
                    b3_buf["full_mean"].append(fm)
                    b3_buf["full_sum"].append(fs)
                    print(f"  [{mkey} {ct} {pname} B3] {aname:38s} {time.time() - ta:5.1f}s", flush=True)
                for k_suf, k_buf in (("tail_mean_lp", "tail_mean"), ("tail_sum_lp", "tail_sum"), ("full_mean_lp", "full_mean"), ("full_sum_lp", "full_sum")):
                    npz_data[f"{mkey}__{pname}__block3__{ct}__{k_suf}"] = np.stack(b3_buf[k_buf], axis=0)
                mod_meta["arms"][ct][f"{pname}__block3"] = b3_names
                meta["max_tile_copy_spread"] = max_spread_global
                save_outputs(out_dir, npz_data, meta)

            pre_cache.clear()
            if device == "cuda":
                import torch
                torch.cuda.empty_cache()

        mod_meta["elapsed_s"] = round(time.time() - t_mod, 2)
        print(f"[{mkey}] Completed in {mod_meta['elapsed_s']}s", flush=True)
        if model_tok_map is None:
            del model
            gc.collect()
            if device == "cuda":
                import torch
                torch.cuda.empty_cache()
            if prune_hf_cache_after_model and local_snapshot is not None:
                hub_repo_dir = local_snapshot.parents[1] if len(local_snapshot.parents) >= 2 else None
                if hub_repo_dir is not None and hub_repo_dir.name.startswith("models--"):
                    shutil.rmtree(hub_repo_dir, ignore_errors=True)
                    print(f"[{mkey}] Pruned HF hub cache dir: {hub_repo_dir.name}", flush=True)

    meta["elapsed_s"] = round(time.time() - t0, 2)
    meta["max_tile_copy_spread"] = max_spread_global
    save_outputs(out_dir, npz_data, meta)
    print(f"\n[M2D-L16] DONE in {meta['elapsed_s']}s | max_tile_copy_spread={max_spread_global:.3e}", flush=True)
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

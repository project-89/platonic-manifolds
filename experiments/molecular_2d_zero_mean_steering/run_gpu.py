"""M2D-L14 GPU runner: Zero-mean differential molecular causal steering in frozen Qwen2.5-7B."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import time

import numpy as np

SEED = 20261218
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
LAM_DIFF = 0.05  # Exact M2D-L13 ridge regularization for historical continuity
DEFAULT_BATCH_SIZE = 200  # Exact divisor of 1,800 (9 identical tiles, zero remainder shape)
SINGLE_CUTS = (14, 18, 21)
ML_LAYERS = (14, 16, 18, 20)
ALL_EXTRACT_LAYERS = (14, 16, 18, 20, 21)
ORACLE_ALPHAS = (0.5, 1.0, 2.0, 4.0)
N_SHUFFLE_PRIMARY = 4
N_SHUFFLE_SECONDARY = 2


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unit(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    nrm = np.linalg.norm(x64, axis=-1, keepdims=True)
    if np.any(nrm <= 1e-12):
        raise ValueError("Zero-norm vector encountered in unit()")
    return x64 / nrm


def unit_or_zero(x: np.ndarray) -> np.ndarray:
    """Unit-normalize nonzero rows; leave exact zero rows at 0 (used strictly for desc_15d)."""
    x64 = np.asarray(x, dtype=np.float64)
    nrm = np.linalg.norm(x64, axis=-1, keepdims=True)
    return np.where(nrm > 1e-12, x64 / np.maximum(nrm, 1e-12), 0.0)


def pca_plane_3(h_fam3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact rank-2 orthonormal plane and native radius of 3 familiar calibration states."""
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
    return y_f3, mu, basis, rad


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
    mode: str = "unit",
    sign_flips: np.ndarray | None = None,
    site_perm: np.ndarray | None = None,
    allow_zero_norm: bool = False,
) -> np.ndarray:
    """Fit L8 within-scaffold partner difference ridge map -> 2D familiar plane coordinates."""
    xp = np.asarray(x_l8_pairs, dtype=np.float64).reshape(len(l8_groups), 2, -1)
    dx = xp[:, 0] - xp[:, 1]  # (960, d_x)
    g = np.asarray(l8_groups, dtype=np.int32)
    a_idx = SITES[g, 0]
    b_idx = SITES[g, 1]
    if site_perm is not None:
        a_idx = site_perm[a_idx]
        b_idx = site_perm[b_idx]
    dy = y_f3[a_idx] - y_f3[b_idx]  # (960, 2)
    if sign_flips is not None:
        dy = dy * np.asarray(sign_flips, dtype=np.float64)[:, None]

    n, d_x = dx.shape
    cov = (dx.T @ dx) / float(n) + lam * np.eye(d_x, dtype=np.float64)
    rhs = (dx.T @ dy) / float(n)
    M = np.linalg.solve(cov, rhs)  # (d_x, 2)

    xq_c = np.asarray(x_query, dtype=np.float64) - mu_mol[None, :]
    raw = xq_c @ M  # (N_q, 2)
    if mode == "unit":
        return (unit_or_zero if allow_zero_norm else unit)(raw)
    if mode == "linear":
        l8_raw = (np.asarray(x_l8_pairs, dtype=np.float64) - mu_mol[None, :]) @ M
        rms = float(np.sqrt(np.mean(np.sum(l8_raw * l8_raw, axis=1))))
        if rms <= 1e-12:
            raise ValueError("Zero calibration RMS in linear mode")
        return raw / rms
    raise ValueError(f"Unknown mode: {mode}")


def load_checkpoint(spec: dict, device: str):
    from huggingface_hub import snapshot_download
    import torch
    from transformers import AutoTokenizer, Qwen2ForCausalLM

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
            raise ValueError(f"SHA-256 mismatch on checkpoint file {name}")
    shards = {p.name for p in local.glob("*.safetensors")}
    expected_shards = {f for f in spec["files"] if f.endswith(".safetensors")}
    if shards != expected_shards:
        raise ValueError("Unexpected safetensors shard set")

    kwargs = {"local_files_only": True, "use_safetensors": True, "attn_implementation": "sdpa"}
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
    tf_major = int(version("transformers").split(".")[0])
    kwargs["dtype" if tf_major >= 5 else "torch_dtype"] = torch.bfloat16
    model = Qwen2ForCausalLM.from_pretrained(str(local), **kwargs).eval()
    if device != "cuda":
        model.to(device)
    if len(model.model.layers) != spec["layers"] or model.config.hidden_size != spec["hidden"]:
        raise ValueError("Model geometry mismatch")
    tok = AutoTokenizer.from_pretrained(str(local), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return model, tok


def extract_last_states(
    model, tok, texts: list[str], layers: tuple[int, ...], device: str
) -> dict[int, np.ndarray]:
    """Extract last-token hidden states at selected layers (exact unpadded single-sequence passes)."""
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


def forward_with_layer_interventions(
    model,
    input_ids,
    attn_mask,
    patch_pos: int,
    interventions: dict[int, tuple[str, object]] | None = None,
):
    """Apply single- or multi-layer causal interventions at `patch_pos`.

    Each entry in `interventions` maps 1-based layer `L -> (op, vec)` where:
      - op == "replace": sets h[:, patch_pos, :] = vec.to(h.dtype)
      - op == "add":     sets h[:, patch_pos, :] = h[:, patch_pos, :] + vec.to(h.dtype)
    """
    hooks = []
    if interventions:
        for L, (op, vec) in interventions.items():
            def _mk(op_mode: str, patch_vec):
                def _after_block(_mod, _args, output):
                    h = output[0] if isinstance(output, tuple) else output
                    if patch_vec.shape != (h.shape[0], h.shape[2]):
                        raise ValueError(
                            f"Patch shape mismatch: {patch_vec.shape} vs {(h.shape[0], h.shape[2])}"
                        )
                    out = h.clone()
                    if op_mode == "replace":
                        out[:, patch_pos, :] = patch_vec.to(h.dtype)
                    elif op_mode == "add":
                        out[:, patch_pos, :] = (h[:, patch_pos, :].float() + patch_vec.float()).to(h.dtype)
                    else:
                        raise ValueError(f"Unknown intervention op: {op_mode}")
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


def _expand_batch_obj(obj, bs: int):
    import torch

    if isinstance(obj, torch.Tensor):
        if obj.ndim >= 1 and obj.shape[0] == 1 and bs > 1:
            return obj.expand(bs, *obj.shape[1:])
        return obj
    if isinstance(obj, tuple):
        return tuple(_expand_batch_obj(x, bs) for x in obj)
    return obj


def capture_pre_cut_state(model, input_ids, attn_mask, min_cut: int):
    """Run layers 0..min_cut-1 once and capture exact inputs to layers[min_cut] via forward_pre_hook."""
    captured = {}

    def _pre_hook(_mod, args, kwargs):
        h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
        kw = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        captured["h"] = h_in.detach().clone()
        captured["kwargs"] = kw
        return None

    # Stop immediately? We only run this once per continuation (bs=1, ~15ms), so full pass is tiny and exact.
    hook = model.model.layers[min_cut].register_forward_pre_hook(_pre_hook, with_kwargs=True)
    try:
        _ = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True)
    finally:
        hook.remove()
    return captured["h"], captured["kwargs"]


def forward_tail_from_layer(
    model,
    h_pre,
    layer_kwargs: dict,
    min_cut: int,
    patch_pos: int,
    interventions: dict[int, tuple[str, object]],
):
    """Exact tail forward starting at output of layers[min_cut - 1] through final RMSNorm."""
    first_vec = next(iter(interventions.values()))[1]
    bs = int(first_vec.shape[0])
    h = h_pre.expand(bs, -1, -1).clone() if h_pre.shape[0] == 1 and bs > 1 else h_pre.clone()
    kw = {k: _expand_batch_obj(v, bs) for k, v in layer_kwargs.items()}

    def _apply_at(tensor, layer_1based: int):
        if layer_1based not in interventions:
            return tensor
        op_mode, patch_vec = interventions[layer_1based]
        if patch_vec.shape != (tensor.shape[0], tensor.shape[2]):
            raise ValueError(f"Patch shape mismatch: {patch_vec.shape} vs {(tensor.shape[0], tensor.shape[2])}")
        out = tensor.clone()
        if op_mode == "replace":
            out[:, patch_pos, :] = patch_vec.to(tensor.dtype)
        elif op_mode == "add":
            out[:, patch_pos, :] = (tensor[:, patch_pos, :].float() + patch_vec.float()).to(tensor.dtype)
        else:
            raise ValueError(f"Unknown intervention op: {op_mode}")
        return out

    # Apply min_cut intervention (output of layers[min_cut - 1])
    h = _apply_at(h, min_cut)
    for idx in range(min_cut, len(model.model.layers)):
        out = model.model.layers[idx](h, **kw)
        h = out[0] if isinstance(out, tuple) else out
        h = _apply_at(h, idx + 1)
    return model.model.norm(h)


def check_parity_for_site(
    model, tok, neutral_prefix: str, layers: tuple[int, ...], device: str
) -> dict:
    """Exact equal-length causal-prefix parity check for full hooks AND exact tail-layer execution."""
    import torch

    prefix_ids = tok.encode(neutral_prefix, add_special_tokens=False)
    patch_pos = len(prefix_ids) - 1
    suffix_a = tok.encode(" adjacent carbons on the ring.", add_special_tokens=False)
    suffix_b = tok.encode(" opposite carbons across the ring.", add_special_tokens=False)
    m = min(len(suffix_a), len(suffix_b))
    tokens = torch.tensor(
        [prefix_ids + suffix_a[:m], prefix_ids + suffix_b[:m]],
        dtype=torch.long,
        device=device,
    )
    mask = torch.ones_like(tokens)
    d_model = int(model.config.hidden_size)
    min_cut = min(layers)

    # Capture native hidden states at `layers`
    captured = {}
    hooks = []
    for L in layers:
        def _mk(layer_idx: int):
            def _hk(_mod, _args, output):
                h = output[0] if isinstance(output, tuple) else output
                captured[layer_idx] = h[:, patch_pos, :].detach().clone()
            return _hk
        hooks.append(model.model.layers[L - 1].register_forward_hook(_mk(L)))

    with torch.inference_mode():
        try:
            h_nat = model.model(input_ids=tokens, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
        finally:
            for hk in hooks:
                hk.remove()

        zeros = torch.zeros((2, d_model), dtype=torch.float32, device=device)
        delta_probe = torch.full((2, d_model), 0.125, dtype=torch.float32, device=device)
        iv_noop_add = {L: ("add", zeros) for L in layers}
        iv_noop_rep = {L: ("replace", captured[L]) for L in layers}
        iv_zero = {L: ("replace", zeros) for L in layers}
        iv_probe = {L: ("add", delta_probe) for L in layers}

        h_noop_add = forward_with_layer_interventions(model, tokens, mask, patch_pos, iv_noop_add)
        h_noop_rep = forward_with_layer_interventions(model, tokens, mask, patch_pos, iv_noop_rep)
        h_zero = forward_with_layer_interventions(model, tokens, mask, patch_pos, iv_zero)
        h_probe_full = forward_with_layer_interventions(model, tokens, mask, patch_pos, iv_probe)

        # Verify exact tail-layer execution matches full hooked forward bit-for-bit (including bs=1 -> bs>1 expansion!)
        h_pre, kw_pre = capture_pre_cut_state(model, tokens, mask, min_cut)
        h_tail_noop = forward_tail_from_layer(model, h_pre, kw_pre, min_cut, patch_pos, iv_noop_add)
        h_tail_probe = forward_tail_from_layer(model, h_pre, kw_pre, min_cut, patch_pos, iv_probe)
        h_pre1, kw_pre1 = capture_pre_cut_state(model, tokens[0:1], mask[0:1], min_cut)
        h_tail_exp = forward_tail_from_layer(model, h_pre1, kw_pre1, min_cut, patch_pos, iv_probe)
        h_full_exp = forward_with_layer_interventions(
            model, tokens[0:1].expand(2, -1), mask[0:1].expand(2, -1), patch_pos, iv_probe
        )

        ref_logits = model(input_ids=tokens, attention_mask=mask, use_cache=False, return_dict=True).logits

        def _err(a, b) -> float:
            return float((a.float() - b.float()).abs().max().item())

        out = {
            "noop_add": _err(h_nat, h_noop_add),
            "noop_replace": _err(h_nat, h_noop_rep),
            "tail_vs_full_noop": _err(h_nat, h_tail_noop),
            "tail_vs_full_probe": _err(h_probe_full, h_tail_probe),
            "tail_expand_vs_full": _err(h_full_exp, h_tail_exp),
            "prefix": _err(h_nat[0, : len(prefix_ids)], h_nat[1, : len(prefix_ids)]),
            "before": _err(h_nat[:, :patch_pos], h_zero[:, :patch_pos]),
            "zero_change": _err(h_nat[:, patch_pos:], h_zero[:, patch_pos:]),
            "head": _err(model.lm_head(h_nat), ref_logits),
        }
    if (
        max(
            out[k]
            for k in (
                "noop_add",
                "noop_replace",
                "tail_vs_full_noop",
                "tail_vs_full_probe",
                "tail_expand_vs_full",
                "prefix",
                "before",
                "head",
            )
        )
        != 0.0
        or out["zero_change"] <= 0.0
    ):
        raise RuntimeError(f"Parity check FAILED for layers={layers}: {out}")
    return out


def score_continuations(
    model,
    tok,
    neutral_prefix: str,
    continuations: list[str],
    interventions_np: dict[int, tuple[str, np.ndarray]] | None,
    device: str,
    batch_size: int = 200,
    pre_cache: dict[tuple[int, int], tuple] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Score mean and sum log-probabilities using exact tail-layer execution and fused cross_entropy."""
    import torch
    import torch.nn.functional as F

    prefix_ids = tok.encode(neutral_prefix, add_special_tokens=False)
    p_len = len(prefix_ids)
    patch_pos = p_len - 1
    cont_seqs = [tok.encode(c, add_special_tokens=False) for c in continuations]
    n_c = len(cont_seqs)
    if interventions_np is None:
        n_q = 1
        min_cut = None
    else:
        first_arr = next(iter(interventions_np.values()))[1]
        n_q = int(first_arr.shape[0])
        for _, arr in interventions_np.values():
            if int(arr.shape[0]) != n_q:
                raise ValueError("Inconsistent query counts across intervention layers")
        min_cut = min(interventions_np.keys())

    mean_lp = np.empty((n_q, n_c), dtype=np.float32)
    sum_lp = np.empty((n_q, n_c), dtype=np.float32)

    with torch.inference_mode():
        for ci, c_ids in enumerate(cont_seqs):
            full = prefix_ids + c_ids
            c_len = len(c_ids)
            base_ids = torch.tensor(full, dtype=torch.long, device=device)
            target_ids = torch.tensor(c_ids, dtype=torch.long, device=device)

            if min_cut is not None:
                cache_key = (min_cut, ci)
                if pre_cache is not None and cache_key in pre_cache:
                    h_pre, kw_pre = pre_cache[cache_key]
                else:
                    inp1 = base_ids.unsqueeze(0)
                    attn1 = torch.ones_like(inp1)
                    h_pre, kw_pre = capture_pre_cut_state(model, inp1, attn1, min_cut)
                    if pre_cache is not None:
                        pre_cache[cache_key] = (h_pre, kw_pre)

            for s0 in range(0, n_q, batch_size):
                s1 = min(s0 + batch_size, n_q)
                bs = s1 - s0
                if interventions_np is None:
                    inp = base_ids.unsqueeze(0).expand(bs, -1)
                    attn = torch.ones_like(inp)
                    h_last = forward_with_layer_interventions(model, inp, attn, patch_pos, None)
                else:
                    iv = {
                        L: (op, torch.tensor(arr[s0:s1], dtype=torch.float32, device=device))
                        for L, (op, arr) in interventions_np.items()
                    }
                    h_last = forward_tail_from_layer(model, h_pre, kw_pre, min_cut, patch_pos, iv)
                logits = model.lm_head(h_last[:, p_len - 1 : p_len + c_len - 1, :]).float()
                targets_flat = target_ids.unsqueeze(0).expand(bs, c_len).reshape(-1)
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets_flat, reduction="none")
                tok_lp = -nll.reshape(bs, c_len)
                s_lp = tok_lp.sum(dim=-1)
                sum_lp[s0:s1, ci] = s_lp.cpu().numpy()
                mean_lp[s0:s1, ci] = (s_lp / float(c_len)).cpu().numpy()
    return mean_lp, sum_lp


def build_mol_views(mol: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
    """Return dict mapping mol_tag -> (l8p, mu_ref, q, allow_zero_norm)."""
    ref_desc_s, l8p_desc_s = standardize_desc(mol["ref_desc"], mol["l8p_desc"])
    _, q_desc_s = standardize_desc(mol["ref_desc"], mol["q_desc"])
    return {
        "topo_live": (
            mol["l8p_topo_live"].astype(np.float64),
            mol["ref_topo_live"].astype(np.float64).mean(axis=0),
            mol["q_topo_live"].astype(np.float64),
            False,
        ),
        "topo_static_full": (
            mol["l8p_topo_fixed"].astype(np.float64),
            mol["ref_topo_fixed"].astype(np.float64).mean(axis=0),
            mol["q_topo_fixed"].astype(np.float64),
            False,
        ),
        "morgan_live": (
            mol["l8p_live"].astype(np.float64),
            mol["ref_live"].astype(np.float64).mean(axis=0),
            mol["q_live"].astype(np.float64),
            False,
        ),
        "morgan_static_full": (
            mol["l8p_fixed"].astype(np.float64),
            mol["ref_fixed"].astype(np.float64).mean(axis=0),
            mol["q_fixed"].astype(np.float64),
            False,
        ),
        "desc_15d": (
            l8p_desc_s,
            ref_desc_s.mean(axis=0),
            q_desc_s,
            True,
        ),
    }


def make_delta_vec(
    mol_views: dict,
    mol_tag: str,
    l8p_group: np.ndarray,
    l9_group: np.ndarray,
    y_f3: np.ndarray,
    basis_f3: np.ndarray,
    rad: float,
    *,
    alpha: float = 1.0,
    mode: str = "unit",
    sign_flips: np.ndarray | None = None,
    swap: bool = False,
) -> np.ndarray:
    """Construct zero-mean displacement vectors Delta_h(x) of shape (1800, D)."""
    l8p, mu_m, q_m, allow_zero = mol_views[mol_tag]
    d_model = basis_f3.shape[0]
    if not swap:
        u = fit_pair_diff_direction(
            l8p, l8p_group, y_f3, mu_m, q_m, mode=mode, sign_flips=sign_flips, allow_zero_norm=allow_zero
        )
        return (alpha * rad * (u @ basis_f3.T)).astype(np.float32)

    out = np.empty((2 * len(l9_group), d_model), dtype=np.float32)
    out_p = out.reshape(len(l9_group), 2, d_model)
    for g_idx, (a, b) in enumerate(SITES):
        sp = np.array([0, 1, 2], dtype=np.int32)
        sp[a], sp[b] = b, a
        u = fit_pair_diff_direction(
            l8p, l8p_group, y_f3, mu_m, q_m, mode=mode, site_perm=sp, allow_zero_norm=allow_zero
        )
        delta = (alpha * rad * (u @ basis_f3.T)).astype(np.float32).reshape(len(l9_group), 2, d_model)
        mask = l9_group == g_idx
        out_p[mask] = delta[mask]
    return out


def check_tokenizer_boundaries(tok, fmt_spec: dict) -> dict:
    """Verify concatenated prefix+continuation tokenization matches separate encoding for all continuations."""
    prefix = fmt_spec["neutral_prefix"]
    p_ids = tok.encode(prefix, add_special_tokens=False)
    mismatches = []
    total = 0
    for sname in fmt_spec["set_order"]:
        for ci, cont in enumerate(fmt_spec["continuations"][sname]):
            total += 1
            c_ids = tok.encode(cont, add_special_tokens=False)
            full_ids = tok.encode(prefix + cont, add_special_tokens=False)
            if full_ids != p_ids + c_ids:
                mismatches.append(f"{sname}[{ci}]")
    if mismatches:
        raise RuntimeError(f"Tokenizer boundary mismatch on continuations: {mismatches}")
    return {"checked": total, "mismatches": 0}


def score_tiled_reference(
    model,
    tok,
    neutral_prefix: str,
    continuations: list[str],
    interventions_single: dict[int, tuple[str, np.ndarray]],
    device: str,
    batch_size: int,
    pre_cache: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Score a single-vector reference tiled to exact `batch_size` and verify against bs=1."""
    tiled_iv = {
        L: (op, np.repeat(vec, batch_size, axis=0))
        for L, (op, vec) in interventions_single.items()
    }
    m_tile, s_tile = score_continuations(
        model, tok, neutral_prefix, continuations, tiled_iv, device, batch_size, pre_cache=pre_cache
    )
    row_spread = float(np.abs(m_tile - m_tile[0:1]).max())
    if row_spread != 0.0:
        raise RuntimeError(f"Non-zero tile row spread ({row_spread}) across identical reference rows")
    m_bs1, _ = score_continuations(
        model, tok, neutral_prefix, continuations, interventions_single, device, batch_size=1, pre_cache=pre_cache
    )
    bs1_vs_tile = float(np.abs(m_tile[0] - m_bs1[0]).max())
    return m_tile[0], s_tile[0], {"tile_row_spread": row_spread, "bs1_vs_tile_max_abs": bs1_vs_tile}


def preflight_format(
    model, tok, fmt_name: str, fmt_spec: dict, device: str
) -> dict:
    """Run all mandatory pre-scoring tokenizer and causal parity checks for one format."""
    neutral = fmt_spec["neutral_prefix"]
    tok_check = check_tokenizer_boundaries(tok, fmt_spec)
    parity: dict[str, dict] = {"tokenizer_boundaries": tok_check}
    for cut in SINGLE_CUTS:
        parity[f"cut{cut}"] = check_parity_for_site(model, tok, neutral, (cut,), device)
    parity["ml_14_20"] = check_parity_for_site(model, tok, neutral, ML_LAYERS, device)
    print(f"[{fmt_name}] Preflight tokenizer ({tok_check['checked']} conts) & all parity checks PASSED", flush=True)
    return parity


def run_format(
    model,
    tok,
    fmt_name: str,
    fmt_spec: dict,
    parity: dict,
    mol_views: dict,
    l8p_group: np.ndarray,
    l9_group: np.ndarray,
    device: str,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], dict]:
    """Run all single-layer (cut14, cut18, cut21) and multi-layer (ml_14_20) steering arms for one format."""
    if (2 * len(l9_group)) % batch_size != 0:
        raise ValueError(
            f"batch_size={batch_size} must divide 2*len(l9_group)={2*len(l9_group)} so every molecular batch shares exact tile shape with reference baselines"
        )
    neutral = fmt_spec["neutral_prefix"]
    cal_prompts = fmt_spec["calibration_prompts"]
    set_order = fmt_spec["set_order"]
    all_conts: list[str] = []
    set_slices: dict[str, tuple[int, int]] = {}
    for sname in set_order:
        c_list = fmt_spec["continuations"][sname]
        set_slices[sname] = (len(all_conts), len(all_conts) + len(c_list))
        all_conts.extend(c_list)

    # 1. Extract calibration and neutral states at all required layers
    h_cal = extract_last_states(model, tok, cal_prompts, ALL_EXTRACT_LAYERS, device)
    h_neu = extract_last_states(model, tok, [neutral], ALL_EXTRACT_LAYERS, device)
    d_model = int(model.config.hidden_size)

    planes: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    layer_geom: dict[str, dict] = {}
    for L in ALL_EXTRACT_LAYERS:
        y_f3, mu_f3, basis_f3, rad = pca_plane_3(h_cal[L])
        planes[L] = (y_f3, mu_f3, basis_f3, rad)
        h_n = h_neu[L][0].astype(np.float64)
        layer_geom[f"L{L}"] = {
            "r_f3": rad,
            "neutral_norm": float(np.linalg.norm(h_n)),
            "mu_f3_norm": float(np.linalg.norm(mu_f3)),
            "mu_minus_neutral_norm": float(np.linalg.norm(mu_f3 - h_n)),
            "site_radii": [float(np.linalg.norm(y_f3[k])) for k in range(3)],
        }

    # 2. Batch-shape-matched unpatched baseline (tiled zero-add at exact `batch_size`, verified against unpatched bs=1!)
    pre_cache: dict[tuple[int, int], tuple] = {}
    zero_row = np.zeros((1, d_model), dtype=np.float32)
    unp_mean, unp_sum, unp_tile_diag = score_tiled_reference(
        model, tok, neutral, all_conts, {SINGLE_CUTS[0]: ("add", zero_row)}, device, batch_size, pre_cache=pre_cache
    )
    unp_raw_m, _ = score_continuations(model, tok, neutral, all_conts, None, device, batch_size=1)
    unp_tile_diag["zero_add_vs_unpatched_bs1_max_abs"] = float(np.abs(unp_mean - unp_raw_m[0]).max())
    parity["unpatched_batch_shape"] = unp_tile_diag

    arrays: dict[str, np.ndarray] = {
        f"{fmt_name}__unpatched_mean_lp": unp_mean,
        f"{fmt_name}__unpatched_sum_lp": unp_sum,
    }
    meta: dict = {
        "set_order": set_order,
        "set_slices": set_slices,
        "continuations": all_conts,
        "parity": parity,
        "layer_geom": layer_geom,
        "sites": {},
    }

    # Pre-draw deterministic sign-flip arrays shared cleanly per (fmt, site)
    fmt_seed_off = 1000 if fmt_name == "format_b" else 2000

    # 3. Single-layer sites: cut14 (primary full suite), cut18, cut21 (secondary depth ladder)
    for cut in SINGLE_CUTS:
        site_key = f"cut{cut}"
        y_f3, mu_f3, basis_f3, rad = planes[cut]
        mu_row = mu_f3.astype(np.float32)[None, :]
        h_fam3_exact = h_cal[cut].astype(np.float32)

        # Reference passes: shape-matched mu_origin + oracles
        mu_m, mu_s, mu_tile_diag = score_tiled_reference(
            model, tok, neutral, all_conts, {cut: ("replace", mu_row)}, device, batch_size, pre_cache=pre_cache
        )
        parity[f"{site_key}_mu_origin_batch_shape"] = mu_tile_diag
        or_rep_ex_m, or_rep_ex_s = score_continuations(
            model, tok, neutral, all_conts, {cut: ("replace", h_fam3_exact)}, device, batch_size, pre_cache=pre_cache
        )
        or_unit_delta = (rad * (unit(y_f3) @ basis_f3.T)).astype(np.float32)
        or_rep_u_m, or_rep_u_s = score_continuations(
            model, tok, neutral, all_conts, {cut: ("replace", mu_row + or_unit_delta)}, device, batch_size, pre_cache=pre_cache
        )
        or_add_ex_m, or_add_ex_s = score_continuations(
            model, tok, neutral, all_conts, {cut: ("add", (h_fam3_exact - mu_row))}, device, batch_size, pre_cache=pre_cache
        )
        arrays[f"{fmt_name}__{site_key}__mu_origin_mean_lp"] = mu_m
        arrays[f"{fmt_name}__{site_key}__mu_origin_sum_lp"] = mu_s
        arrays[f"{fmt_name}__{site_key}__oracle_replace_exact_mean_lp"] = or_rep_ex_m
        arrays[f"{fmt_name}__{site_key}__oracle_replace_exact_sum_lp"] = or_rep_ex_s
        arrays[f"{fmt_name}__{site_key}__oracle_replace_unit_mean_lp"] = or_rep_u_m
        arrays[f"{fmt_name}__{site_key}__oracle_replace_unit_sum_lp"] = or_rep_u_s
        arrays[f"{fmt_name}__{site_key}__oracle_add_exact_mean_lp"] = or_add_ex_m
        arrays[f"{fmt_name}__{site_key}__oracle_add_exact_sum_lp"] = or_add_ex_s

        or_dose_m, or_dose_s = [], []
        for alpha in ORACLE_ALPHAS:
            dm, ds = score_continuations(
                model, tok, neutral, all_conts, {cut: ("add", alpha * or_unit_delta)}, device, batch_size, pre_cache=pre_cache
            )
            or_dose_m.append(dm)
            or_dose_s.append(ds)
        arrays[f"{fmt_name}__{site_key}__oracle_add_unit_dose_mean_lp"] = np.stack(or_dose_m, axis=0)
        arrays[f"{fmt_name}__{site_key}__oracle_add_unit_dose_sum_lp"] = np.stack(or_dose_s, axis=0)

        # Build arms
        rng = np.random.default_rng(SEED + fmt_seed_off + cut)
        n_shuf = N_SHUFFLE_PRIMARY if cut == 14 else N_SHUFFLE_SECONDARY
        flips_topo = [rng.choice(np.array([-1.0, 1.0]), size=len(l8p_group)) for _ in range(n_shuf)]
        flips_morg = [rng.choice(np.array([-1.0, 1.0]), size=len(l8p_group)) for _ in range(N_SHUFFLE_PRIMARY)] if cut == 14 else []

        arm_specs: list[tuple[str, str, np.ndarray]] = []
        # Additive arms
        arm_specs.append(("topo_live__add", "add", make_delta_vec(mol_views, "topo_live", l8p_group, l9_group, y_f3, basis_f3, rad)))
        arm_specs.append(("topo_static_full__add", "add", make_delta_vec(mol_views, "topo_static_full", l8p_group, l9_group, y_f3, basis_f3, rad)))
        arm_specs.append(("topo_live__add_swap", "add", make_delta_vec(mol_views, "topo_live", l8p_group, l9_group, y_f3, basis_f3, rad, swap=True)))
        for si in range(n_shuf):
            arm_specs.append((f"topo_live__add_shuffle_{si}", "add", make_delta_vec(mol_views, "topo_live", l8p_group, l9_group, y_f3, basis_f3, rad, sign_flips=flips_topo[si])))
        arm_specs.append(("morgan_live__add", "add", make_delta_vec(mol_views, "morgan_live", l8p_group, l9_group, y_f3, basis_f3, rad)))
        arm_specs.append(("morgan_live__add_swap", "add", make_delta_vec(mol_views, "morgan_live", l8p_group, l9_group, y_f3, basis_f3, rad, swap=True)))
        arm_specs.append(("desc_15d__add", "add", make_delta_vec(mol_views, "desc_15d", l8p_group, l9_group, y_f3, basis_f3, rad)))

        if cut == 14:
            arm_specs.append(("topo_live__add_alpha2", "add", make_delta_vec(mol_views, "topo_live", l8p_group, l9_group, y_f3, basis_f3, rad, alpha=2.0)))
            arm_specs.append(("topo_live__add_linear", "add", make_delta_vec(mol_views, "topo_live", l8p_group, l9_group, y_f3, basis_f3, rad, mode="linear")))
            arm_specs.append(("morgan_static_full__add", "add", make_delta_vec(mol_views, "morgan_static_full", l8p_group, l9_group, y_f3, basis_f3, rad)))
            for si in range(N_SHUFFLE_PRIMARY):
                arm_specs.append((f"morgan_live__add_shuffle_{si}", "add", make_delta_vec(mol_views, "morgan_live", l8p_group, l9_group, y_f3, basis_f3, rad, sign_flips=flips_morg[si])))

            # Matched replacement ablation suite at cut14 (exact M2D-L13 replace op -> scored vs unpatched AND mu_origin)
            d_tl = make_delta_vec(mol_views, "topo_live", l8p_group, l9_group, y_f3, basis_f3, rad)
            d_tl_sw = make_delta_vec(mol_views, "topo_live", l8p_group, l9_group, y_f3, basis_f3, rad, swap=True)
            arm_specs.append(("topo_live__replace", "replace", (mu_row + d_tl).astype(np.float32)))
            arm_specs.append(("topo_live__replace_swap", "replace", (mu_row + d_tl_sw).astype(np.float32)))
            for si in range(N_SHUFFLE_PRIMARY):
                d_sh = make_delta_vec(mol_views, "topo_live", l8p_group, l9_group, y_f3, basis_f3, rad, sign_flips=flips_topo[si])
                arm_specs.append((f"topo_live__replace_shuffle_{si}", "replace", (mu_row + d_sh).astype(np.float32)))
            d_ml = make_delta_vec(mol_views, "morgan_live", l8p_group, l9_group, y_f3, basis_f3, rad)
            d_ml_sw = make_delta_vec(mol_views, "morgan_live", l8p_group, l9_group, y_f3, basis_f3, rad, swap=True)
            d_ds = make_delta_vec(mol_views, "desc_15d", l8p_group, l9_group, y_f3, basis_f3, rad)
            arm_specs.append(("morgan_live__replace", "replace", (mu_row + d_ml).astype(np.float32)))
            arm_specs.append(("morgan_live__replace_swap", "replace", (mu_row + d_ml_sw).astype(np.float32)))
            arm_specs.append(("desc_15d__replace", "replace", (mu_row + d_ds).astype(np.float32)))

        arm_names = [a[0] for a in arm_specs]
        res_m, res_s = [], []
        for arm_name, op, vec in arm_specs:
            t0 = time.monotonic()
            m_lp, s_lp = score_continuations(
                model, tok, neutral, all_conts, {cut: (op, vec)}, device, batch_size, pre_cache=pre_cache
            )
            res_m.append(m_lp)
            res_s.append(s_lp)
            print(f"  [{fmt_name}] {site_key} {arm_name} done in {time.monotonic()-t0:.1f}s", flush=True)

        arrays[f"{fmt_name}__{site_key}__mean_lp"] = np.stack(res_m, axis=0)
        arrays[f"{fmt_name}__{site_key}__sum_lp"] = np.stack(res_s, axis=0)
        meta["sites"][site_key] = {
            "layers": [cut],
            "r_f3": rad,
            "oracle_alphas": list(ORACLE_ALPHAS),
            "arms": arm_names,
        }

    # 5. Multi-layer site: ml_14_20 ({14, 16, 18, 20}, per-layer step = 0.25 * r_f3[L])
    site_key = "ml_14_20"
    w_ml = 1.0 / float(len(ML_LAYERS))
    or_ml_unit = {L: (w_ml * planes[L][3] * (unit(planes[L][0]) @ planes[L][2].T)).astype(np.float32) for L in ML_LAYERS}
    or_ml_exact = {L: (w_ml * (h_cal[L].astype(np.float64) - planes[L][1][None, :])).astype(np.float32) for L in ML_LAYERS}
    or_ml_rep = {L: h_cal[L].astype(np.float32) for L in ML_LAYERS}

    or_ex_m, or_ex_s = score_continuations(
        model, tok, neutral, all_conts, {L: ("add", or_ml_exact[L]) for L in ML_LAYERS}, device, batch_size, pre_cache=pre_cache
    )
    or_rp_m, or_rp_s = score_continuations(
        model, tok, neutral, all_conts, {L: ("replace", or_ml_rep[L]) for L in ML_LAYERS}, device, batch_size, pre_cache=pre_cache
    )
    arrays[f"{fmt_name}__{site_key}__oracle_add_exact_mean_lp"] = or_ex_m
    arrays[f"{fmt_name}__{site_key}__oracle_add_exact_sum_lp"] = or_ex_s
    arrays[f"{fmt_name}__{site_key}__oracle_replace_exact_mean_lp"] = or_rp_m
    arrays[f"{fmt_name}__{site_key}__oracle_replace_exact_sum_lp"] = or_rp_s

    or_dose_m, or_dose_s = [], []
    for alpha in ORACLE_ALPHAS:
        dm, ds = score_continuations(
            model, tok, neutral, all_conts, {L: ("add", alpha * or_ml_unit[L]) for L in ML_LAYERS}, device, batch_size, pre_cache=pre_cache
        )
        or_dose_m.append(dm)
        or_dose_s.append(ds)
    arrays[f"{fmt_name}__{site_key}__oracle_add_unit_dose_mean_lp"] = np.stack(or_dose_m, axis=0)
    arrays[f"{fmt_name}__{site_key}__oracle_add_unit_dose_sum_lp"] = np.stack(or_dose_s, axis=0)

    rng_ml = np.random.default_rng(SEED + fmt_seed_off + 99)
    flips_ml = [rng_ml.choice(np.array([-1.0, 1.0]), size=len(l8p_group)) for _ in range(N_SHUFFLE_SECONDARY)]
    ml_arm_defs = [
        ("topo_live__add", "topo_live", False, None),
        ("topo_static_full__add", "topo_static_full", False, None),
        ("topo_live__add_swap", "topo_live", True, None),
        ("topo_live__add_shuffle_0", "topo_live", False, flips_ml[0]),
        ("topo_live__add_shuffle_1", "topo_live", False, flips_ml[1]),
        ("morgan_live__add", "morgan_live", False, None),
        ("morgan_live__add_swap", "morgan_live", True, None),
        ("desc_15d__add", "desc_15d", False, None),
    ]
    ml_names, ml_m, ml_s = [], [], []
    for arm_name, mtag, do_swap, fl in ml_arm_defs:
        t0 = time.monotonic()
        iv_np = {
            L: (
                "add",
                make_delta_vec(
                    mol_views,
                    mtag,
                    l8p_group,
                    l9_group,
                    planes[L][0],
                    planes[L][2],
                    planes[L][3],
                    alpha=w_ml,
                    sign_flips=fl,
                    swap=do_swap,
                ),
            )
            for L in ML_LAYERS
        }
        m_lp, s_lp = score_continuations(
            model, tok, neutral, all_conts, iv_np, device, batch_size, pre_cache=pre_cache
        )
        ml_names.append(arm_name)
        ml_m.append(m_lp)
        ml_s.append(s_lp)
        print(f"  [{fmt_name}] {site_key} {arm_name} done in {time.monotonic()-t0:.1f}s", flush=True)

    arrays[f"{fmt_name}__{site_key}__mean_lp"] = np.stack(ml_m, axis=0)
    arrays[f"{fmt_name}__{site_key}__sum_lp"] = np.stack(ml_s, axis=0)
    meta["sites"][site_key] = {
        "layers": list(ML_LAYERS),
        "per_layer_weight": w_ml,
        "oracle_alphas": list(ORACLE_ALPHAS),
        "arms": ml_names,
    }
    return arrays, meta


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--execution-commit", default="")
    args = ap.parse_args()

    t_start = time.monotonic()
    bundle_dir = args.bundle_dir.resolve()
    manifest = json.loads((bundle_dir / "manifest.json").read_bytes())
    for name, expected in manifest.items():
        if digest(bundle_dir / name) != expected:
            raise ValueError(f"Bundle integrity check failed on {name}")

    lock = json.loads((bundle_dir / "lock.json").read_bytes())
    mol = dict(np.load(bundle_dir / "molecular.npz"))
    texts = json.loads((bundle_dir / "texts.json").read_bytes())
    spec = lock["model"]

    exec_commit = args.execution_commit.strip()
    if not exec_commit:
        exec_commit = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    if len(exec_commit) != 40 or any(c not in "0123456789abcdef" for c in exec_commit.lower()):
        raise ValueError(f"Invalid --execution-commit (expected 40-char git SHA): {exec_commit!r}")

    torch.manual_seed(SEED)
    torch.set_grad_enabled(False)
    print(f"=== Loading {spec['repo']} ({spec['revision'][:10]}) on {args.device} ===", flush=True)
    model, tok = load_checkpoint(spec, args.device)

    mol_views = build_mol_views(mol)
    l8p_group = mol["l8p_group"].astype(np.int32)
    l9_group = mol["l9_group"].astype(np.int32)

    # Mandatory pre-scoring preflight across BOTH formats and ALL sites before any scoring runs!
    preflight_by_fmt: dict[str, dict] = {}
    for fmt_name in ("format_b", "format_a"):
        preflight_by_fmt[fmt_name] = preflight_format(model, tok, fmt_name, texts[fmt_name], args.device)

    all_arrays: dict[str, np.ndarray] = {}
    formats_meta: dict[str, dict] = {}
    for fmt_name in ("format_b", "format_a"):
        print(f"\n=== Running {fmt_name} ===", flush=True)
        arrs, fmeta = run_format(
            model,
            tok,
            fmt_name,
            texts[fmt_name],
            preflight_by_fmt[fmt_name],
            mol_views,
            l8p_group,
            l9_group,
            args.device,
            args.batch_size,
        )
        all_arrays.update(arrs)
        formats_meta[fmt_name] = fmeta

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out_dir / "part_s_steer.npz", **all_arrays)
    meta = {
        "experiment": "M2D-L14",
        "tier": lock["tier"],
        "repo": spec["repo"],
        "revision": spec["revision"],
        "execution_commit": exec_commit,
        "run_gpu_sha256": digest(Path(__file__).resolve()),
        "bundle_lock": lock,
        "device": args.device,
        "precision": "BF16",
        "batch_size": args.batch_size,
        "seed": SEED,
        "formats": formats_meta,
        "elapsed_s": time.monotonic() - t_start,
    }
    with (out_dir / "run_meta.json").open("x") as f:
        json.dump(meta, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    print(f"\n=== M2D-L14 complete in {meta['elapsed_s']:.1f}s -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()

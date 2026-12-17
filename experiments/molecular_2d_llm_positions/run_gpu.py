"""Self-contained GPU runner for M2D-L11 (Parts A, B, C) on pinned Qwen2.5 checkpoints.

Runs standalone on a Colab G4/L4 GPU or local MPS/CUDA device with only the prepared
bundle directory (molecular.npz, texts.json, lock.json, manifest.json) as input.
Zero test-label access during calibration; exact parity check prior to any steering.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import svd

AXES = 32
SEED = 892101
N_PERM = 999
N_SHUFFLE_STEER = 4
TOL = 1e-10
GROUPS = ("2-3", "2-4", "3-4")
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
LAYERS_REP = (7, 14, 21)
LAYERS_STEER = (14, 7)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def unit(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x64, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or float(n.min()) <= 1e-12:
        raise ValueError(f"Zero or non-finite vector norm encountered (min={float(n.min())})")
    return x64 / n


def pca_chart(train: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered k-dim PCA strictly on train; project train & queries without leakage."""
    tr = np.asarray(train, dtype=np.float64)
    q = np.asarray(queries, dtype=np.float64)
    mu = tr.mean(axis=0, keepdims=True)
    a = tr - mu
    b = q - mu
    u, s, vt = svd(a, full_matrices=False)
    active = int(np.sum(s > s[0] * 1e-12))
    if active < k:
        raise ValueError(f"Insufficient rank: active={active} < k={k}")
    basis = vt[:k].T  # (D, k)
    tr_proj = a @ basis
    q_proj = b @ basis
    q_norm = np.linalg.norm(b, axis=1, keepdims=True)
    if not np.isfinite(q_norm).all() or float(q_norm.min()) <= 1e-12:
        raise ValueError("Zero centered query norm")
    return tr_proj, q_proj, q_norm, mu[0], basis


def fit_procrustes(x_unit: np.ndarray, y_unit: np.ndarray) -> np.ndarray:
    """Closed-form orthogonal Procrustes Q in O(k) maximizing tr(Q^T X^T Y)."""
    u, _, vt = svd(x_unit.T @ y_unit, full_matrices=False)
    return u @ vt


def within_element_shuffle(rng: np.random.Generator, elem: np.ndarray) -> np.ndarray:
    idx = np.arange(len(elem))
    for v in np.unique(elem):
        grp = np.flatnonzero(elem == v)
        idx[grp] = rng.permutation(grp)
    return idx


def credit(margin: np.ndarray) -> np.ndarray:
    return (margin > TOL).astype(np.float64) + 0.5 * (np.abs(margin) <= TOL)


def site_axes(y: np.ndarray) -> np.ndarray:
    """[n_wordings, 3, d] -> [n_wordings, 3_contrasts, d] (2-3, 2-4, 3-4)."""
    y3 = y.reshape(-1, 3, y.shape[-1])
    return y3[:, SITES[:, 0]] - y3[:, SITES[:, 1]]


def score_margins(pred: np.ndarray, axes_mat: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Compute exact L9 individual margins [n_wordings, n_pairs, 2] (positive = correct)."""
    # axes_mat: [W, 3, d], pred: [2*P, d]
    w_count = axes_mat.shape[0]
    raw = pred @ axes_mat.reshape(-1, axes_mat.shape[-1]).T  # [2*P, W*3]
    raw = raw.reshape(len(group), 2, w_count, 3)
    picked = raw[np.arange(len(group)), :, :, group]  # [P, 2, W]
    # Mol 0 is lower site (+1 on axis = site_lo - site_hi), Mol 1 is higher site (-1).
    signed = picked * np.array([1.0, -1.0])[None, :, None]
    return signed.transpose(2, 0, 1)  # [W, P, 2]


def ring_metric_distances(centroids_3: np.ndarray) -> dict:
    """Check 1D ring metric ordering: d(ortho, para) > max(d(ortho, meta), d(meta, para))."""
    c = unit(centroids_3)
    d_om = float(1.0 - np.dot(c[0], c[1]))
    d_op = float(1.0 - np.dot(c[0], c[2]))
    d_mp = float(1.0 - np.dot(c[1], c[2]))
    return {
        "d_ortho_meta": d_om,
        "d_ortho_para": d_op,
        "d_meta_para": d_mp,
        "meta_strictly_between": bool(d_op > max(d_om, d_mp)),
    }


def load_checkpoint(spec: dict, device: str):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import Qwen2ForCausalLM, AutoTokenizer

    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA device required")
        free, _ = torch.cuda.mem_get_info()
        if free < spec["weight_bytes"] + 4 * (1 << 30):
            raise RuntimeError("Insufficient GPU memory")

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


def extract_hidden_states(
    model,
    tok,
    texts: list[str],
    layers: tuple[int, ...],
    device: str,
    batch_size: int = 128,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Extract last-token (primary) and sink-stripped unit-mean (diag) states at selected layers."""
    import torch

    n = len(texts)
    d_model = int(model.config.hidden_size)
    last_out = {L: np.empty((n, d_model), dtype=np.float32) for L in layers}
    mean_out = {L: np.empty((n, d_model), dtype=np.float32) for L in layers}

    # Pre-tokenize cleanly; left/right padding handled explicitly via true token lengths.
    enc_all = [tok.encode(s, add_special_tokens=False) for s in texts]
    if any(len(ids) == 0 for ids in enc_all):
        raise ValueError("Empty tokenized text encountered")

    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for L in layers:
        def _make_hook(layer_idx: int):
            def _hook(_mod, _args, output):
                h = output[0] if isinstance(output, tuple) else output
                captured[layer_idx] = h.detach()
            return _hook
        hooks.append(model.model.layers[L - 1].register_forward_hook(_make_hook(L)))

    pad_id = int(tok.pad_token_id)
    try:
        with torch.inference_mode():
            for s0 in range(0, n, batch_size):
                s1 = min(s0 + batch_size, n)
                batch_ids = enc_all[s0:s1]
                lens = [len(x) for x in batch_ids]
                max_len = max(lens)
                input_ids = torch.full((s1 - s0, max_len), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((s1 - s0, max_len), dtype=torch.long, device=device)
                for bi, seq in enumerate(batch_ids):
                    input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    attn_mask[bi, : len(seq)] = 1

                captured.clear()
                _ = model.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    use_cache=False,
                    return_dict=True,
                )
                row_idx = torch.arange(s1 - s0, device=device)
                last_pos = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=device)

                for L in layers:
                    h = captured[L].float()  # (B, T, D)
                    last_vec = h[row_idx, last_pos]
                    last_out[L][s0:s1] = last_vec.cpu().numpy()

                    # Sink-stripped unit-sphere mean over tokens 1..len-1 (fallback 0 if len==1).
                    h_unit = h / torch.linalg.norm(h, dim=-1, keepdim=True).clamp_min(1e-12)
                    means = []
                    for bi, ln in enumerate(lens):
                        start = 1 if ln > 1 else 0
                        means.append(h_unit[bi, start:ln].mean(dim=0))
                    mean_out[L][s0:s1] = torch.stack(means, dim=0).cpu().numpy()
    finally:
        for hk in hooks:
            hk.remove()
    return last_out, mean_out


def forward_with_last_prefix_patch(model, input_ids, attn_mask, cut: int, patch_pos: int, patch_vec=None):
    """Run forward pass, optionally replacing residual stream at `patch_pos` after block `cut`."""
    captured = []

    def _after_block(_mod, _args, output):
        h = output[0] if isinstance(output, tuple) else output
        if patch_vec is None:
            captured.append(h[:, patch_pos, :].detach().clone())
            return None
        if patch_vec.shape != (h.shape[0], h.shape[2]):
            raise ValueError(f"Patch shape mismatch: {patch_vec.shape} vs {(h.shape[0], h.shape[2])}")
        out = h.clone()
        out[:, patch_pos, :] = patch_vec.to(h.dtype)
        return (out, *output[1:]) if isinstance(output, tuple) else out

    hook = model.model.layers[cut - 1].register_forward_hook(_after_block)
    try:
        out_h = model.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
    finally:
        hook.remove()
    return out_h, (captured[0] if captured else None)


def check_steering_parity(model, tok, neutral_prefix: str, cut: int, device: str) -> dict:
    """Exact ladder.py causal-injection parity check: noop=0, before=0, zero_change>0, head=0."""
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
    with torch.inference_mode():
        h_nat, native_vec = forward_with_last_prefix_patch(model, tokens, mask, cut, patch_pos, None)
        h_noop, _ = forward_with_last_prefix_patch(model, tokens, mask, cut, patch_pos, native_vec)
        h_zero, _ = forward_with_last_prefix_patch(
            model, tokens, mask, cut, patch_pos, torch.zeros_like(native_vec)
        )
        ref_logits = model(input_ids=tokens, attention_mask=mask, use_cache=False, return_dict=True).logits

        def _err(a, b) -> float:
            return float((a.float() - b.float()).abs().max().item())

        check = {
            "noop": _err(h_nat, h_noop),
            "prefix": _err(h_nat[0, : len(prefix_ids)], h_nat[1, : len(prefix_ids)]),
            "before": _err(h_nat[:, :patch_pos], h_zero[:, :patch_pos]),
            "zero_change": _err(h_nat[:, patch_pos:], h_zero[:, patch_pos:]),
            "head": _err(model.lm_head(h_nat), ref_logits),
        }
    if max(check[k] for k in ("noop", "prefix", "before", "head")) != 0.0 or check["zero_change"] <= 0.0:
        raise ValueError(f"Steering parity check failed at cut={cut}: {check}")
    return check


def score_steering_continuations(
    model,
    tok,
    neutral_prefix: str,
    continuations: list[str],
    cut: int,
    patches: np.ndarray | None,
    device: str,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean_lp [N, C], sum_lp [N, C]) of each continuation given per-row patch at prefix end."""
    import torch

    prefix_ids = tok.encode(neutral_prefix, add_special_tokens=False)
    patch_pos = len(prefix_ids) - 1
    cont_ids = [tok.encode(c, add_special_tokens=False) for c in continuations]
    if any(len(c) == 0 for c in cont_ids):
        raise ValueError("Empty continuation tokenization")
    n_cont = len(cont_ids)
    n_rows = 1 if patches is None else len(patches)
    mean_lp = np.empty((n_rows, n_cont), dtype=np.float32)
    sum_lp = np.empty((n_rows, n_cont), dtype=np.float32)

    with torch.inference_mode():
        for ci, c_seq in enumerate(cont_ids):
            full_seq = prefix_ids + c_seq
            seq_len = len(full_seq)
            c_len = len(c_seq)
            base_tokens = torch.tensor(full_seq, dtype=torch.long, device=device)
            targets = torch.tensor(c_seq, dtype=torch.long, device=device)
            # Logit at position (patch_pos + j) predicts c_seq[j].
            pred_positions = torch.arange(patch_pos, patch_pos + c_len, dtype=torch.long, device=device)

            for s0 in range(0, n_rows, batch_size):
                s1 = min(s0 + batch_size, n_rows)
                b = s1 - s0
                inp = base_tokens.unsqueeze(0).expand(b, seq_len).contiguous()
                mask = torch.ones((b, seq_len), dtype=torch.long, device=device)
                pv = None if patches is None else torch.as_tensor(patches[s0:s1], device=device)
                h, _ = forward_with_last_prefix_patch(model, inp, mask, cut, patch_pos, pv)
                # Compute logits ONLY at continuation prediction positions in FP32.
                logits = model.lm_head(h[:, pred_positions, :]).float()  # (B, c_len, V)
                log_probs = logits.gather(2, targets.view(1, c_len, 1).expand(b, c_len, 1)).squeeze(2)
                log_probs = log_probs - logits.logsumexp(dim=-1)
                s_lp = log_probs.sum(dim=1)
                m_lp = s_lp / float(c_len)
                sum_lp[s0:s1, ci] = s_lp.cpu().numpy()
                mean_lp[s0:s1, ci] = m_lp.cpu().numpy()
    return mean_lp, sum_lp


def run_part_a(probe_states: dict[str, np.ndarray]) -> dict:
    """Exact M2D-L10 text-only diagnostic ruler on LLM hidden states."""
    q = unit(probe_states["familiar"])      # (3, D)
    y_l10 = unit(probe_states["l10"]).reshape(-1, 3, q.shape[1])    # (15, 3, D)
    y_l9 = unit(probe_states["l9_primary"]).reshape(-1, 3, q.shape[1])  # (8, 3, D)
    y_ex = unit(probe_states["example"]).reshape(1, 3, q.shape[1])
    y_ctrl = unit(probe_states["control"]).reshape(1, 3, q.shape[1])
    bare = unit(probe_states["bare"])       # (3, D)
    binary = unit(probe_states["binary"])   # (2, D)

    def _center3(x: np.ndarray) -> np.ndarray:
        return unit(x - x.mean(axis=-2, keepdims=True))

    def _sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b.swapaxes(-2, -1)

    return {
        "primary_sim": _sim(q[None], y_l10).astype(np.float64),          # (15, 3, 3)
        "centered_sim": _sim(_center3(q)[None], _center3(y_l10)).astype(np.float64),
        "bare_sim": _sim(bare[None], y_l10).astype(np.float64),
        "control_sim": _sim(q[None], y_ctrl).astype(np.float64),
        "l9_sim": _sim(q[None], y_l9).astype(np.float64),
        "l9_centered_sim": _sim(_center3(q)[None], _center3(y_l9)).astype(np.float64),
        "example_sim": _sim(q[None], y_ex).astype(np.float64),
        "example_centered_sim": _sim(_center3(q)[None], _center3(y_ex)).astype(np.float64),
        "binary_sim": _sim(bare[[0, 2]], binary).astype(np.float64),     # (2, 2)
        "ring_metric_familiar": ring_metric_distances(q),
        "ring_metric_l10_mean": ring_metric_distances(y_l10.mean(axis=0)),
        "ring_metric_l9_mean": ring_metric_distances(y_l9.mean(axis=0)),
    }


def run_part_b_for_layer(
    h_ref_3: np.ndarray,      # (4095, 3, D) for pos in [2, 3, 4]
    h_ref_orig: np.ndarray,   # (4095, D)
    h_probes: np.ndarray,     # (n_probes, D) ordered [l9_primary(24), example(3), familiar(3), l10(45)]
    mol: dict[str, np.ndarray],
    run_perms: bool = True,
) -> dict:
    """Fit Procrustes strictly on 4,095 L8 refs; score L9 900 fresh pairs on familiar & unfamiliar."""
    ref_pos = mol["ref_pos"] - 2  # 0, 1, 2
    ref_elem = mol["ref_elem"]
    l9_group = mol["l9_group"]
    n_refs = len(ref_pos)
    row_idx = np.arange(n_refs)

    # Molecular charts (fit strictly on 4,095 L8 refs).
    tr_live, q_live_p, _, _, _ = pca_chart(mol["ref_live"], mol["q_live"], AXES)
    _, q_fixed_p, _, _, _ = pca_chart(mol["ref_live"], mol["q_fixed"], AXES)
    tr_live_u = unit(tr_live)
    q_live_u = unit(q_live_p)
    q_fixed_u = unit(q_fixed_p)

    # Scalar descriptors control: drop zero-variance columns on refs.
    d_std = mol["ref_desc"].std(axis=0)
    keep_d = d_std > 1e-12
    k_desc = int(np.sum(keep_d))
    tr_desc_raw = (mol["ref_desc"][:, keep_d] - mol["ref_desc"][:, keep_d].mean(0)) / d_std[keep_d]
    q_desc_raw = (mol["q_desc"][:, keep_d] - mol["ref_desc"][:, keep_d].mean(0)) / d_std[keep_d]
    # Rank of descriptor matrix on refs.
    _, sd_vals, _ = svd(tr_desc_raw, full_matrices=False)
    k_desc = int(np.sum(sd_vals > sd_vals[0] * 1e-10))
    tr_desc_p, q_desc_p, _, _, _ = pca_chart(tr_desc_raw, q_desc_raw, k_desc)
    tr_desc_u = unit(tr_desc_p)
    q_desc_u = unit(q_desc_p)

    # Primary LLM reference states (position-final reordered L8 prose).
    h_ref = h_ref_3[row_idx, ref_pos]  # (4095, D)
    y_tr_p, y_pr_p, y_pr_n, _, _ = pca_chart(h_ref, h_probes, AXES)
    y_tr_u = unit(y_tr_p)
    y_pr_proj = y_pr_p / y_pr_n  # exact L8/L9 full-centered-norm projection
    axes_proj = site_axes(y_pr_proj)  # (25, 3, 32): [0..7]=L9, [8]=example, [9]=familiar, [10..24]=L10

    q_real = fit_procrustes(tr_live_u, y_tr_u)
    rng = np.random.default_rng(SEED)
    shuf_order = within_element_shuffle(rng, ref_elem)
    q_shuf = fit_procrustes(tr_live_u, y_tr_u[shuf_order])

    # Descriptor control into leading k_desc LLM axes.
    y_tr_d, y_pr_d, y_pr_dn, _, _ = pca_chart(h_ref, h_probes, k_desc)
    q_desc_rot = fit_procrustes(tr_desc_u, unit(y_tr_d))
    axes_desc = site_axes(y_pr_d / y_pr_dn)

    # Original-order L8 prose diagnostic fit.
    y_tr_o, y_pr_o, y_pr_on, _, _ = pca_chart(h_ref_orig, h_probes, AXES)
    q_orig_rot = fit_procrustes(tr_live_u, unit(y_tr_o))
    axes_orig = site_axes(y_pr_o / y_pr_on)

    # Causal label-swap counterfactuals: 3 contrast-specific swaps (2-3, 2-4, 3-4).
    swap_margins = np.empty((axes_proj.shape[0], len(l9_group), 2), dtype=np.float64)
    for g_idx, (a, b) in enumerate(SITES):
        swapped_pos = ref_pos.copy()
        swapped_pos[ref_pos == a] = b
        swapped_pos[ref_pos == b] = a
        h_ref_sw = h_ref_3[row_idx, swapped_pos]
        ys_tr, ys_pr, ys_n, _, _ = pca_chart(h_ref_sw, h_probes, AXES)
        q_sw = fit_procrustes(tr_live_u, unit(ys_tr))
        m_sw = score_margins(q_live_u @ q_sw, site_axes(ys_pr / ys_n), l9_group)
        mask_g = l9_group == g_idx
        swap_margins[:, mask_g, :] = m_sw[:, mask_g, :]

    m_live = score_margins(q_live_u @ q_real, axes_proj, l9_group)
    m_fixed = score_margins(q_fixed_u @ q_real, axes_proj, l9_group)
    m_shuf = score_margins(q_live_u @ q_shuf, axes_proj, l9_group)
    m_desc = score_margins(q_desc_u @ q_desc_rot, axes_desc, l9_group)
    m_orig = score_margins(q_live_u @ q_orig_rot, axes_orig, l9_group)

    # Full-space and projected text contrast cosines between unfamiliar wordings and familiar [index 9].
    full_ax = site_axes(unit(h_probes))
    proj_ax = axes_proj
    def _cos_to_fam(ax_mat: np.ndarray) -> np.ndarray:
        fam = unit(ax_mat[9])  # (3, d)
        return (unit(ax_mat) * fam[None]).sum(axis=-1)  # (25, 3)

    # 1D ring metric on rotated live molecular predictions grouped by true site (2, 3, 4).
    pred_live = q_live_u @ q_real  # (1800, 32)
    pair_sites = np.array([SITES[g] for g in l9_group]).reshape(-1)  # (1800,) in {0, 1, 2}
    mol_centroids = np.stack([pred_live[pair_sites == s].mean(axis=0) for s in range(3)], axis=0)

    out = {
        "margins_live": m_live.astype(np.float32),
        "margins_fixed": m_fixed.astype(np.float32),
        "margins_shuffle": m_shuf.astype(np.float32),
        "margins_desc": m_desc.astype(np.float32),
        "margins_swap": swap_margins.astype(np.float32),
        "margins_orig_order": m_orig.astype(np.float32),
        "text_cos_full": _cos_to_fam(full_ax).astype(np.float32),
        "text_cos_proj": _cos_to_fam(proj_ax).astype(np.float32),
        "ring_metric_mol_pred": ring_metric_distances(mol_centroids),
        "k_desc": k_desc,
    }

    if run_perms:
        # 999 within-element permutations for L9 primary (8 triplets) and L10 (15 triplets) and familiar.
        rng_p = np.random.default_rng(SEED + 1)
        null_l9_twice = np.empty((N_PERM, len(l9_group)), dtype=np.uint16)
        null_l10_twice = np.empty((N_PERM, len(l9_group)), dtype=np.uint16)
        null_fam_twice = np.empty((N_PERM, len(l9_group)), dtype=np.uint16)
        ax_l9 = axes_proj[:8]
        ax_fam = axes_proj[9:10]
        ax_l10 = axes_proj[10:25]
        for pi in range(N_PERM):
            perm_idx = within_element_shuffle(rng_p, ref_elem)
            q_p = fit_procrustes(tr_live_u, y_tr_u[perm_idx])
            pred_p = q_live_u @ q_p
            null_l9_twice[pi] = np.rint(2.0 * credit(score_margins(pred_p, ax_l9, l9_group)).sum(axis=(0, 2))).astype(np.uint16)
            null_l10_twice[pi] = np.rint(2.0 * credit(score_margins(pred_p, ax_l10, l9_group)).sum(axis=(0, 2))).astype(np.uint16)
            null_fam_twice[pi] = np.rint(2.0 * credit(score_margins(pred_p, ax_fam, l9_group)).sum(axis=(0, 2))).astype(np.uint16)
        out["null_l9_twice"] = null_l9_twice
        out["null_l10_twice"] = null_l10_twice
        out["null_fam_twice"] = null_fam_twice
    return out


def run_part_c_for_layer(
    model,
    tok,
    h_steer_3: np.ndarray,    # (4095, 3, D) captured at final token of steering calibration prompt
    h_oracle_fam: np.ndarray, # (3, D) captured at final token of familiar steering prompt
    mol: dict[str, np.ndarray],
    texts: dict,
    cut: int,
    device: str,
    batch_size: int = 128,
) -> dict:
    """Live causal steering at layer `cut` into frozen LLM blank neutral prompt."""
    ref_pos = mol["ref_pos"] - 2
    ref_elem = mol["ref_elem"]
    l9_group = mol["l9_group"]
    n_refs = len(ref_pos)
    row_idx = np.arange(n_refs)
    pair_sites = np.array([SITES[g] for g in l9_group]).reshape(-1)  # (1800,) in {0, 1, 2}

    tr_live, q_live_p, _, _, _ = pca_chart(mol["ref_live"], mol["q_live"], AXES)
    _, q_fixed_p, _, _, _ = pca_chart(mol["ref_live"], mol["q_fixed"], AXES)
    tr_live_u = unit(tr_live)
    q_live_u = unit(q_live_p)
    q_fixed_u = unit(q_fixed_p)

    # Descriptor control.
    d_std = mol["ref_desc"].std(axis=0)
    keep_d = d_std > 1e-12
    tr_desc_raw = (mol["ref_desc"][:, keep_d] - mol["ref_desc"][:, keep_d].mean(0)) / d_std[keep_d]
    q_desc_raw = (mol["q_desc"][:, keep_d] - mol["ref_desc"][:, keep_d].mean(0)) / d_std[keep_d]
    _, sd_vals, _ = svd(tr_desc_raw, full_matrices=False)
    k_desc = int(np.sum(sd_vals > sd_vals[0] * 1e-10))
    tr_desc_p, q_desc_p, _, _, _ = pca_chart(tr_desc_raw, q_desc_raw, k_desc)
    tr_desc_u, q_desc_u = unit(tr_desc_p), unit(q_desc_p)

    # Reference PCA + radius strictly from 4,095 calibration steering states.
    h_ref = h_steer_3[row_idx, ref_pos]  # (4095, D)
    y_tr_p, y_or_p, _, mu_y, basis_y = pca_chart(h_ref, h_oracle_fam, AXES)
    y_tr_u = unit(y_tr_p)
    r_proj = float(np.linalg.norm(y_tr_p, axis=1).mean())

    def _decode(u_hat: np.ndarray, mu: np.ndarray = mu_y, basis: np.ndarray = basis_y, rad: float = r_proj) -> np.ndarray:
        return (mu[None, :] + rad * (u_hat @ basis.T)).astype(np.float32)

    q_real = fit_procrustes(tr_live_u, y_tr_u)
    patches_by_arm: dict[str, np.ndarray] = {
        "live": _decode(q_live_u @ q_real),
        "fixed": _decode(q_fixed_u @ q_real),
    }

    # Descriptor patches.
    y_tr_d, _, _, mu_d, basis_d = pca_chart(h_ref, h_oracle_fam, k_desc)
    r_proj_d = float(np.linalg.norm(y_tr_d, axis=1).mean())
    q_desc_rot = fit_procrustes(tr_desc_u, unit(y_tr_d))
    patches_by_arm["desc"] = _decode(q_desc_u @ q_desc_rot, mu=mu_d, basis=basis_d, rad=r_proj_d)

    # 4 independent within-element shuffled calibration rotations.
    rng = np.random.default_rng(SEED + 100 + cut)
    for si in range(N_SHUFFLE_STEER):
        ord_s = within_element_shuffle(rng, ref_elem)
        q_s = fit_procrustes(tr_live_u, y_tr_u[ord_s])
        patches_by_arm[f"shuffle_{si}"] = _decode(q_live_u @ q_s)

    # Contrast-specific label-swapped calibration rotations.
    swap_patches = np.empty((2 * len(l9_group), h_ref.shape[1]), dtype=np.float32)
    for g_idx, (a, b) in enumerate(SITES):
        swapped_pos = ref_pos.copy()
        swapped_pos[ref_pos == a] = b
        swapped_pos[ref_pos == b] = a
        h_ref_sw = h_steer_3[row_idx, swapped_pos]
        ys_tr, _, _, mu_sw, basis_sw = pca_chart(h_ref_sw, h_oracle_fam, AXES)
        r_sw = float(np.linalg.norm(ys_tr, axis=1).mean())
        q_sw = fit_procrustes(tr_live_u, unit(ys_tr))
        p_sw = _decode(q_live_u @ q_sw, mu=mu_sw, basis=basis_sw, rad=r_sw).reshape(len(l9_group), 2, -1)
        mask_g = l9_group == g_idx
        swap_patches.reshape(len(l9_group), 2, -1)[mask_g] = p_sw[mask_g]
    patches_by_arm["swap"] = swap_patches

    # Oracle familiar-state ceiling (3 unique vectors indexed by pair_sites).
    oracle_3 = _decode(unit(y_or_p))  # (3, D)

    # Score all continuation sets!
    neutral = texts["neutral_prefix"]
    cont_sets = texts["steering_continuations"]
    all_conts = []
    set_slices = {}
    for sname in ("unfamiliar_primary", "unfamiliar_alt", "familiar_control"):
        c_list = cont_sets[sname]
        set_slices[sname] = (len(all_conts), len(all_conts) + len(c_list))
        all_conts.extend(c_list)

    unpatched_mean, unpatched_sum = score_steering_continuations(
        model, tok, neutral, all_conts, cut, None, device, batch_size=batch_size
    )
    oracle_mean3, oracle_sum3 = score_steering_continuations(
        model, tok, neutral, all_conts, cut, oracle_3, device, batch_size=batch_size
    )

    arm_names = list(patches_by_arm.keys())
    results_mean = {}
    results_sum = {}
    for arm in arm_names:
        t0 = time.monotonic()
        m_lp, s_lp = score_steering_continuations(
            model, tok, neutral, all_conts, cut, patches_by_arm[arm], device, batch_size=batch_size
        )
        results_mean[arm] = m_lp
        results_sum[arm] = s_lp
        print(f"  steer cut={cut} arm={arm} done in {time.monotonic()-t0:.1f}s", flush=True)

    return {
        "cut": cut,
        "r_proj": r_proj,
        "set_slices": set_slices,
        "continuations": all_conts,
        "unpatched_mean_lp": unpatched_mean[0],    # (9,)
        "unpatched_sum_lp": unpatched_sum[0],
        "oracle_3_mean_lp": oracle_mean3,          # (3, 9)
        "oracle_3_sum_lp": oracle_sum3,
        "arms": arm_names,
        "mean_lp": np.stack([results_mean[a] for a in arm_names], axis=0),  # (A, 1800, 9)
        "sum_lp": np.stack([results_sum[a] for a in arm_names], axis=0),
    }


def run_model(bundle_dir: Path, size: str, out_dir: Path, device: str, batch_size: int) -> dict:
    import torch

    started = time.monotonic()
    manifest = json.loads((bundle_dir / "manifest.json").read_bytes())
    for name, expected in manifest.items():
        if digest(bundle_dir / name) != expected:
            raise ValueError(f"Bundle integrity check failed: {name}")

    lock = json.loads((bundle_dir / "lock.json").read_bytes())
    spec = lock["models"][size]
    mol = dict(np.load(bundle_dir / "molecular.npz"))
    texts = json.loads((bundle_dir / "texts.json").read_bytes())

    torch.manual_seed(SEED)
    torch.set_grad_enabled(False)
    print(f"=== Loading {spec['repo']} ({spec['revision'][:10]}) on {device} ===", flush=True)
    model, tok = load_checkpoint(spec, device)

    # Mandatory parity checks on all steering layers BEFORE scoring.
    parity_checks = {}
    for cut in LAYERS_STEER:
        parity_checks[str(cut)] = check_steering_parity(model, tok, texts["neutral_prefix"], cut, device)
    print("Parity checks PASSED:", parity_checks, flush=True)

    # 1. Extract representation hidden states (Parts A & B):
    #    - 4,095 * 3 = 12,285 reordered reference variants
    #    - 4,095 original-order reference prose
    #    - Probe texts: L9 (8*3=24), example (3), familiar (3), L10 (15*3=45), control (3), bare (3), binary (2) = 83
    ref_flat = [s for trio in texts["ref_variants"] for s in trio]
    ref_orig = texts["ref_orig_prose"]
    l9_flat = [s for k in texts["l9_order"][:8] for s in texts["l9_wordings"][k]]
    ex_flat = texts["l9_wordings"]["example"]
    fam_flat = texts["familiar"]
    l10_flat = [s for k in texts["l10_order"] for s in texts["l10_wordings"][k]]
    ctrl_flat = texts["control"]
    bare_flat = texts["bare"]
    bin_flat = texts["binary"]
    probes_all = l9_flat + ex_flat + fam_flat + l10_flat + ctrl_flat + bare_flat + bin_flat
    assert len(probes_all) == 83

    t0 = time.monotonic()
    print(f"Extracting Part A/B hidden states for {len(ref_flat) + len(ref_orig) + len(probes_all)} texts...", flush=True)
    h_ref_last, h_ref_mean = extract_hidden_states(model, tok, ref_flat, LAYERS_REP, device, batch_size)
    h_orig_last, h_orig_mean = extract_hidden_states(model, tok, ref_orig, LAYERS_REP, device, batch_size)
    h_pr_last, h_pr_mean = extract_hidden_states(model, tok, probes_all, LAYERS_REP, device, batch_size)
    print(f"Part A/B extraction done in {time.monotonic()-t0:.1f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=False)

    # Run Part A & Part B across layers and both pooling modes (last primary, mean diagnostic).
    part_a_meta = {}
    part_b_meta = {}
    part_a_arrays = {}
    part_b_arrays = {}

    for pool_name, (hr_map, ho_map, hp_map) in (
        ("last", (h_ref_last, h_orig_last, h_pr_last)),
        ("mean", (h_ref_mean, h_orig_mean, h_pr_mean)),
    ):
        for L in LAYERS_REP:
            tag = f"{pool_name}_L{L}"
            hp = hp_map[L]
            probe_dict = {
                "l9_primary": hp[0:24],
                "example": hp[24:27],
                "familiar": hp[27:30],
                "l10": hp[30:75],
                "control": hp[75:78],
                "bare": hp[78:81],
                "binary": hp[81:83],
            }
            pa = run_part_a(probe_dict)
            part_a_meta[tag] = {
                k: v for k, v in pa.items() if isinstance(v, dict)
            }
            for k, v in pa.items():
                if isinstance(v, np.ndarray):
                    part_a_arrays[f"{tag}__{k}"] = v

            hr3 = hr_map[L].reshape(4095, 3, -1)
            run_perms = (pool_name == "last" and L == 14)
            pb = run_part_b_for_layer(hr3, ho_map[L], hp[:75], mol, run_perms=run_perms)
            part_b_meta[tag] = {
                "ring_metric_mol_pred": pb["ring_metric_mol_pred"],
                "k_desc": pb["k_desc"],
            }
            for k, v in pb.items():
                if isinstance(v, np.ndarray):
                    part_b_arrays[f"{tag}__{k}"] = v
            print(f"  Part A+B {tag} complete", flush=True)

    np.savez_compressed(out_dir / "part_a.npz", **part_a_arrays)
    np.savez_compressed(out_dir / "part_b.npz", **part_b_arrays)

    # 2. Part C: Extract steering calibration states & run live causal steering.
    t0 = time.monotonic()
    steer_ref_texts = [s + texts["steering_suffix"] for s in ref_flat]
    oracle_fam_texts = texts["oracle_familiar_prompts"]
    print(f"Extracting Part C steering calibration states ({len(steer_ref_texts)} texts)...", flush=True)
    h_st_last, _ = extract_hidden_states(model, tok, steer_ref_texts, LAYERS_STEER, device, batch_size)
    h_or_last, _ = extract_hidden_states(model, tok, oracle_fam_texts, LAYERS_STEER, device, batch_size)
    print(f"Steering calibration extraction done in {time.monotonic()-t0:.1f}s", flush=True)

    part_c_arrays = {}
    part_c_meta = {}
    for cut in LAYERS_STEER:
        pc = run_part_c_for_layer(
            model,
            tok,
            h_st_last[cut].reshape(4095, 3, -1),
            h_or_last[cut],
            mol,
            texts,
            cut,
            device,
            batch_size=batch_size,
        )
        part_c_meta[f"cut{cut}"] = {
            "cut": pc["cut"],
            "r_proj": pc["r_proj"],
            "set_slices": pc["set_slices"],
            "continuations": pc["continuations"],
            "arms": pc["arms"],
        }
        for k in ("unpatched_mean_lp", "unpatched_sum_lp", "oracle_3_mean_lp", "oracle_3_sum_lp", "mean_lp", "sum_lp"):
            part_c_arrays[f"cut{cut}__{k}"] = pc[k]

    np.savez_compressed(out_dir / "part_c.npz", **part_c_arrays)

    meta = {
        "tier": lock["tier"],
        "commit": lock["commit"],
        "pre_run_bundle_sha256": digest(bundle_dir / "lock.json"),
        "size": size,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "device": device,
        "precision": "BF16",
        "axes": AXES,
        "seed": SEED,
        "n_perm": N_PERM,
        "n_shuffle_steer": N_SHUFFLE_STEER,
        "parity_checks": parity_checks,
        "part_a_meta": part_a_meta,
        "part_b_meta": part_b_meta,
        "part_c_meta": part_c_meta,
        "seconds": time.monotonic() - started,
        "versions": {k: version(k) for k in ("numpy", "scipy", "torch", "transformers", "safetensors")},
        "part_a_sha256": digest(out_dir / "part_a.npz"),
        "part_b_sha256": digest(out_dir / "part_b.npz"),
        "part_c_sha256": digest(out_dir / "part_c.npz"),
    }
    if device == "cuda":
        meta["gpu"] = torch.cuda.get_device_name()
        meta["cuda"] = torch.version.cuda
        meta["max_memory_allocated"] = int(torch.cuda.max_memory_allocated())

    with (out_dir / "run_meta.json").open("x") as f:
        json.dump(meta, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    print(f"=== COMPLETE {spec['repo']} in {meta['seconds']:.1f}s ===", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--sizes", nargs="+", default=["7", "1.5"])
    ap.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        run_model(args.bundle_dir, size, args.out_dir / f"qwen_{size}", args.device, args.batch)


if __name__ == "__main__":
    main()

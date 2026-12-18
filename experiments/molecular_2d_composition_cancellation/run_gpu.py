"""Self-contained GPU runner for M2D-L13A (composition-cancellation ladder in frozen Qwen2.5-7B & 1.5B).

Runs standalone on a Colab G4/L4 GPU with only the prepared bundle directory as input.
Zero neural networks on the molecular side; zero test-label access during calibration; exact steering parity check.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import eigh, svd

SEED = 892301
N_PERM = 999
N_SHUFFLE_STEER = 4
TOL = 1e-10
LAM_X = 1e-2       # Regularized covariance whitening on L8 512D/256D molecular coords (fixed from L8 check)
LAM_REC = 1e-2     # Regularized recipe projection onto top-32 L8 recipe PCs
LAM_DIFF = 5e-2    # Regularized ridge/orthogonal fit on L8 960 within-scaffold partner differences
AXES_32 = 32
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
LAYERS_ALIGN = (21, 14, 7)
LAYERS_STEER = (7, 14)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def unit(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x64, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or float(n.min()) <= 1e-12:
        raise ValueError(f"Zero or non-finite vector norm encountered (min={float(n.min())})")
    return x64 / n


def unit_or_zero(x: np.ndarray) -> np.ndarray:
    """Unit-normalize nonzero rows; preserve exact zero rows (for degenerate identical-descriptor isomer pairs)."""
    x64 = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x64).all():
        raise ValueError("Non-finite vector encountered")
    n = np.linalg.norm(x64, axis=-1, keepdims=True)
    return np.where(n > 1e-12, x64 / np.maximum(n, 1e-12), 0.0)


def credit(margin: np.ndarray) -> np.ndarray:
    return (margin > TOL).astype(np.float64) + 0.5 * (np.abs(margin) <= TOL)


def within_element_shuffle(rng: np.random.Generator, elem: np.ndarray) -> np.ndarray:
    idx = np.arange(len(elem))
    for v in np.unique(elem):
        grp = np.flatnonzero(elem == v)
        idx[grp] = rng.permutation(grp)
    return idx


def pca_chart(train: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered k-dim PCA strictly on train; project train and queries without leakage."""
    tr = np.asarray(train, dtype=np.float64)
    q = np.asarray(queries, dtype=np.float64)
    mu = tr.mean(axis=0, keepdims=True)
    a = tr - mu
    b = q - mu
    _, s, vt = svd(a, full_matrices=False)
    active = int(np.sum(s > s[0] * 1e-12))
    if active < k:
        raise ValueError(f"Insufficient rank: active={active} < k={k}")
    basis = vt[:k].T  # (D, k)
    return a @ basis, b @ basis, mu[0], basis


def fit_rect_procrustes(x_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    """Closed-form rectangular orthogonal Procrustes Q in R^{dx x dy} with Q^T Q = I_dy (when dx >= dy)."""
    u, _, vt = svd(x_tr.T @ y_tr, full_matrices=False)
    return u @ vt


def whiten_train_query(x_tr: np.ndarray, x_q: np.ndarray, lam: float = LAM_X) -> tuple[np.ndarray, np.ndarray]:
    """Fit centered regularized whitening (Sigma_tr + lam*I)^{-1/2} strictly on x_tr; return unit rows."""
    tr = np.asarray(x_tr, dtype=np.float64)
    q = np.asarray(x_q, dtype=np.float64)
    mu = tr.mean(axis=0, keepdims=True)
    tr_c = tr - mu
    q_c = q - mu
    cov = (tr_c.T @ tr_c) / float(len(tr_c))
    evals, evecs = eigh(cov)
    inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 0.0) + lam)) @ evecs.T
    return unit(tr_c @ inv_sqrt), unit(q_c @ inv_sqrt)


def standardize_desc(tr_desc: np.ndarray, q_desc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tr = np.asarray(tr_desc, dtype=np.float64)
    q = np.asarray(q_desc, dtype=np.float64)
    mu = tr.mean(axis=0)
    sd = tr.std(axis=0)
    keep = sd > 1e-12
    return (tr[:, keep] - mu[keep]) / sd[keep], (q[:, keep] - mu[keep]) / sd[keep]


def residualize_recipe_states(h_full: np.ndarray, h_recipe: np.ndarray, k_rec: int = 32, lam: float = LAM_REC) -> np.ndarray:
    """Project out L8 recipe-only (Sentences 2-3) variance while preserving exact native mean(h_full)."""
    hf = np.asarray(h_full, dtype=np.float64)
    hr = np.asarray(h_recipe, dtype=np.float64)
    mu_f = hf.mean(axis=0, keepdims=True)
    mu_r = hr.mean(axis=0, keepdims=True)
    hf_c = hf - mu_f
    hr_c = hr - mu_r
    _, s, vt = svd(hr_c, full_matrices=False)
    k = min(k_rec, int(np.sum(s > s[0] * 1e-12)))
    R = hr_c @ vt[:k].T  # (N, k)
    # Solve (R^T R / N + lam I) W = R^T hf_c / N
    n = float(len(hf))
    gram = (R.T @ R) / n + lam * np.eye(k)
    rhs = (R.T @ hf_c) / n
    W = np.linalg.solve(gram, rhs)  # (k, D)
    return hf - R @ W  # exact mean(h_resid) == mean(hf)!


def fit_pair_diff_map(
    x_l8_pairs: np.ndarray,    # (1920, Dx)
    l8_group: np.ndarray,      # (960,)
    y_3_coords: np.ndarray,    # (3, Dy) target coordinates in basis_y
    x_l8_refs_mu: np.ndarray,  # (Dx,) mean from L8 refs for centering single queries
    x_q_single: np.ndarray,    # (1800, Dx) unseen L9 single molecules
    lam: float = LAM_DIFF,
    sign_flips: np.ndarray | None = None,
    site_perm: np.ndarray | None = None,
    pure_procrustes: bool = False,
    allow_zero_norm: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit strictly on L8 960 within-scaffold partner differences dX -> dY; predict single L9 mols & L9 diffs."""
    xp = np.asarray(x_l8_pairs, dtype=np.float64).reshape(len(l8_group), 2, -1)
    dx = xp[:, 0] - xp[:, 1]  # (960, Dx), exact Δmass = 0!
    sites_eff = SITES if site_perm is None else site_perm[SITES]
    dy = y_3_coords[sites_eff[l8_group, 0]] - y_3_coords[sites_eff[l8_group, 1]]  # (960, Dy)
    if sign_flips is not None:
        dy = dy * sign_flips[:, None]

    norm_fn = unit_or_zero if allow_zero_norm else unit
    if pure_procrustes:
        M = fit_rect_procrustes(norm_fn(dx), unit(dy))
    else:
        n = float(len(dx))
        A = (dx.T @ dx) / n + lam * np.eye(dx.shape[1])
        B = (dx.T @ dy) / n
        M = np.linalg.solve(A, B)

    xq = np.asarray(x_q_single, dtype=np.float64)
    pred_single = norm_fn((xq - x_l8_refs_mu[None, :]) @ M)
    xq_p = xq.reshape(-1, 2, xq.shape[1])
    pred_diff = norm_fn((xq_p[:, 0] - xq_p[:, 1]) @ M)
    return pred_single, pred_diff


def site_axes(y: np.ndarray) -> np.ndarray:
    """[W, 3, d] -> [W, 3_contrasts, d] (2-3, 2-4, 3-4)."""
    y3 = y.reshape(-1, 3, y.shape[-1])
    return y3[:, SITES[:, 0]] - y3[:, SITES[:, 1]]


def score_single_margins(pred_u: np.ndarray, axes_mat: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Compute [W, P, 2] individual margins (positive = correct) for single-molecule predictions."""
    w_count = axes_mat.shape[0]
    raw = pred_u @ axes_mat.reshape(-1, axes_mat.shape[-1]).T  # (2P, 3W)
    raw = raw.reshape(len(group), 2, w_count, 3)
    picked = raw[np.arange(len(group)), :, :, group]  # (P, 2, W)
    signed = picked * np.array([1.0, -1.0])[None, :, None]
    return signed.transpose(2, 0, 1)  # (W, P, 2)


def score_diff_margins(pred_diff_u: np.ndarray, axes_mat: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Compute [W, P] pair-difference margins (positive = correct) for Δx = x_0 - x_1 predictions."""
    w_count = axes_mat.shape[0]
    raw = pred_diff_u @ axes_mat.reshape(-1, axes_mat.shape[-1]).T  # (P, 3W)
    raw = raw.reshape(len(group), w_count, 3)
    return raw[np.arange(len(group)), :, group].T  # (W, P)


def load_checkpoint(spec: dict, device: str):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA device required")
        free, _ = torch.cuda.mem_get_info()
        if free < spec["weight_bytes"] + 3 * (1 << 30):
            raise RuntimeError(f"Insufficient GPU memory: free={free}")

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
    model, tok, texts: list[str], layers: tuple[int, ...], device: str, batch_size: int = 128
) -> dict[int, np.ndarray]:
    """Extract last-token hidden states at selected layers."""
    import torch

    n = len(texts)
    d_model = int(model.config.hidden_size)
    out = {L: np.empty((n, d_model), dtype=np.float32) for L in layers}
    enc_all = [tok.encode(s, add_special_tokens=False) for s in texts]
    if any(len(ids) == 0 for ids in enc_all):
        raise ValueError("Empty tokenized text encountered")

    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for L in layers:
        def _mk(layer_idx: int):
            def _hk(_mod, _args, output):
                h = output[0] if isinstance(output, tuple) else output
                captured[layer_idx] = h.detach()
            return _hk
        hooks.append(model.model.layers[L - 1].register_forward_hook(_mk(L)))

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
                _ = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True)
                row_idx = torch.arange(s1 - s0, device=device)
                last_pos = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=device)
                for L in layers:
                    out[L][s0:s1] = captured[L].float()[row_idx, last_pos].cpu().numpy()
    finally:
        for hk in hooks:
            hk.remove()
    return out


def forward_with_last_prefix_patch(model, input_ids, attn_mask, cut: int, patch_pos: int, patch_vec=None):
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
            input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True
        ).last_hidden_state
    finally:
        hook.remove()
    return out_h, (captured[0] if captured else None)


def check_steering_parity(model, tok, neutral_prefix: str, cut: int, device: str) -> dict:
    """Mandatory causal-injection parity check: noop=0, prefix=0, before=0, head=0, zero_change>0."""
    import torch

    prefix_ids = tok.encode(neutral_prefix, add_special_tokens=False)
    cont_ids = tok.encode(" adjacent carbons on the ring.", add_special_tokens=False)
    full_ids = torch.tensor([prefix_ids + cont_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(full_ids)
    patch_pos = len(prefix_ids) - 1

    with torch.inference_mode():
        h_clean, h_cut = forward_with_last_prefix_patch(model, full_ids, attn, cut, patch_pos, None)
        h_noop, _ = forward_with_last_prefix_patch(model, full_ids, attn, cut, patch_pos, h_cut)
        h_zero, _ = forward_with_last_prefix_patch(model, full_ids, attn, cut, patch_pos, torch.zeros_like(h_cut))
        logits_clean = model.lm_head(h_clean)
        logits_noop = model.lm_head(h_noop)
        logits_zero = model.lm_head(h_zero)
        # Also verify prefix-only capture matches full-sequence capture at patch_pos
        p_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
        _, h_cut_prefix = forward_with_last_prefix_patch(model, p_ids, torch.ones_like(p_ids), cut, patch_pos, None)

        noop_diff = float((logits_noop - logits_clean).abs().max().item())
        prefix_diff = float((h_cut_prefix - h_cut).abs().max().item())
        before_diff = float((h_zero[:, :patch_pos, :] - h_clean[:, :patch_pos, :]).abs().max().item())
        zero_change = float((logits_zero[:, patch_pos:, :] - logits_clean[:, patch_pos:, :]).abs().max().item())
        head_direct = model(input_ids=full_ids, attention_mask=attn, use_cache=False).logits
        head_diff = float((head_direct - logits_clean).abs().max().item())

    out = {
        "noop": noop_diff,
        "prefix": prefix_diff,
        "before": before_diff,
        "head": head_diff,
        "zero_change": zero_change,
    }
    if noop_diff != 0.0 or prefix_diff != 0.0 or before_diff != 0.0 or head_diff != 0.0 or zero_change <= 0.0:
        raise RuntimeError(f"Steering parity check FAILED at cut={cut}: {out}")
    return out


def score_steering_continuations(
    model, tok, neutral_prefix: str, continuations: list[str], cut: int, patches: np.ndarray | None, device: str, batch_size: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    """Score mean and sum log-probabilities of each continuation given neutral prefix + optional cut patch."""
    import torch
    import torch.nn.functional as F

    prefix_ids = tok.encode(neutral_prefix, add_special_tokens=False)
    p_len = len(prefix_ids)
    patch_pos = p_len - 1
    cont_seqs = [tok.encode(c, add_special_tokens=False) for c in continuations]
    n_c = len(cont_seqs)
    n_q = 1 if patches is None else len(patches)

    mean_lp = np.empty((n_q, n_c), dtype=np.float32)
    sum_lp = np.empty((n_q, n_c), dtype=np.float32)

    with torch.inference_mode():
        for ci, c_ids in enumerate(cont_seqs):
            full = prefix_ids + c_ids
            c_len = len(c_ids)
            base_ids = torch.tensor(full, dtype=torch.long, device=device)
            target_ids = torch.tensor(c_ids, dtype=torch.long, device=device)
            for s0 in range(0, n_q, batch_size):
                s1 = min(s0 + batch_size, n_q)
                bs = s1 - s0
                inp = base_ids.unsqueeze(0).expand(bs, -1)
                attn = torch.ones_like(inp)
                p_vec = None if patches is None else torch.tensor(patches[s0:s1], dtype=torch.float32, device=device)
                h_last, _ = forward_with_last_prefix_patch(model, inp, attn, cut, patch_pos, p_vec)
                # Next-token logits predicting c_ids[0..c_len-1] sit at positions [p_len-1 .. p_len+c_len-2]
                logits = model.lm_head(h_last[:, p_len - 1 : p_len + c_len - 1, :]).float()
                logp = F.log_softmax(logits, dim=-1)
                tok_lp = logp.gather(-1, target_ids.view(1, c_len, 1).expand(bs, c_len, 1)).squeeze(-1)
                s_lp = tok_lp.sum(dim=-1)
                sum_lp[s0:s1, ci] = s_lp.cpu().numpy()
                mean_lp[s0:s1, ci] = (s_lp / float(c_len)).cpu().numpy()
    return mean_lp, sum_lp


def build_alignment_arms_for_layer(
    h_ref3: np.ndarray,        # (4095, 3, D)
    h_recipe: np.ndarray,      # (4095, D)
    h_pos9: np.ndarray,        # (9, D)
    h_fam3: np.ndarray,        # (3, D)
    h_probes: np.ndarray,      # (75, D) [L9 24 + ex 3 + fam 3 + L10 45]
    mol: dict[str, np.ndarray],
    run_perms: bool,
) -> dict[str, np.ndarray]:
    """Run all 5 composition-cancellation alignment arms + matched controls at one layer."""
    ref_pos = mol["ref_pos"] - 2          # (4095,) in {0, 1, 2}
    ref_elem = mol["ref_elem"]            # (4095,) in {0, 1, 2}
    l8p_group = mol["l8p_group"]          # (960,)
    l9_group = mol["l9_group"]            # (900,)
    n_refs = len(ref_pos)
    row_idx = np.arange(n_refs)
    cell9 = ref_elem * 3 + ref_pos        # (4095,) in {0..8}

    # Native unit probe contrast axes in full R^D (25 triplets x 3 contrasts x D)
    # 0..7: L9 primary, 8: example, 9: familiar, 10..24: L10
    hp_u = unit(h_probes)
    native_axes = site_axes(hp_u)  # (25, 3, D)

    def _eval_native(pred_basis_u: np.ndarray, basis_y: np.ndarray, allow_zero: bool = False) -> np.ndarray:
        # Lift unit prediction in basis_y into R^D (remains unit norm since basis_y^T basis_y = I!)
        pred_D = (unit_or_zero if allow_zero else unit)(pred_basis_u @ basis_y.T)
        return score_single_margins(pred_D, native_axes, l9_group).astype(np.float32)

    def _eval_proj_hist(pred_basis_u: np.ndarray, mu_y: np.ndarray, basis_y: np.ndarray) -> np.ndarray:
        """Exact historical M2D-L11 projected readout dividing by full centered probe norm ||h - mu_y||."""
        hc = h_probes.astype(np.float64) - mu_y[None, :]
        full_norm = np.maximum(np.linalg.norm(hc, axis=1, keepdims=True), 1e-12)
        hp_p = (hc @ basis_y) / full_norm
        return score_single_margins(pred_basis_u, site_axes(hp_p), l9_group).astype(np.float32)

    out: dict[str, np.ndarray] = {}

    # Prepare molecular representations (strictly fitted on L8!)
    tr_live_32, q_live_32, _, _ = pca_chart(mol["ref_live"], mol["q_live"], AXES_32)
    tr_live_32u, q_live_32u = unit(tr_live_32), unit(q_live_32)
    tr_live_w, q_live_w = whiten_train_query(mol["ref_live"], mol["q_live"], LAM_X)
    _, q_fixed_q_w = whiten_train_query(mol["ref_live"], mol["q_fixed"], LAM_X)
    tr_static_w, q_static_w = whiten_train_query(mol["ref_fixed"], mol["q_fixed"], LAM_X)
    tr_topo_w, q_topo_w = whiten_train_query(mol["ref_topo_live"], mol["q_topo_live"], LAM_X)
    tr_topo_s_w, q_topo_s_w = whiten_train_query(mol["ref_topo_fixed"], mol["q_topo_fixed"], LAM_X)
    tr_desc_s, q_desc_s = standardize_desc(mol["ref_desc"], mol["q_desc"])
    tr_desc_w, q_desc_w = whiten_train_query(tr_desc_s, q_desc_s, LAM_X)

    # Also prepare raw centered means for pair_diff_l8_960 (live & end-to-end static)
    mu_live = mol["ref_live"].astype(np.float64).mean(axis=0)
    mu_static = mol["ref_fixed"].astype(np.float64).mean(axis=0)
    mu_topo = mol["ref_topo_live"].astype(np.float64).mean(axis=0)
    mu_topo_s = mol["ref_topo_fixed"].astype(np.float64).mean(axis=0)
    mu_desc = tr_desc_s.mean(axis=0)
    _, l8p_desc_s = standardize_desc(mol["ref_desc"], mol["l8p_desc"])

    # ---- ARM 1: baseline_full_prose_32d (exact M2D-L11 replay) & ARM 1b: matched_full_prose_whitened ----
    h_ref = h_ref3[row_idx, ref_pos]
    y_b1, _, mu_b1, basis_b1 = pca_chart(h_ref, h_probes, AXES_32)
    y_b1_u = unit(y_b1)
    q_b1 = fit_rect_procrustes(tr_live_32u, y_b1_u)
    q_b1_w = fit_rect_procrustes(tr_live_w, y_b1_u)
    out["baseline_full_prose_32d__native"] = _eval_native(q_live_32u @ q_b1, basis_b1)
    out["baseline_full_prose_32d__proj_hist"] = _eval_proj_hist(q_live_32u @ q_b1, mu_b1, basis_b1)
    out["matched_full_prose_whitened__native"] = _eval_native(unit(q_live_w @ q_b1_w), basis_b1)
    out["matched_full_prose_whitened__proj_hist"] = _eval_proj_hist(unit(q_live_w @ q_b1_w), mu_b1, basis_b1)

    # ---- ARM 2: recipe_subtracted_prose (high-rank contextual composition cancellation) ----
    h_resid = residualize_recipe_states(h_ref, h_recipe, k_rec=32, lam=LAM_REC)
    y_r2, _, mu_r2, basis_r2 = pca_chart(h_resid, h_probes, AXES_32)
    y_r2_u = unit(y_r2)
    q_r2 = fit_rect_procrustes(tr_live_w, y_r2_u)
    q_r2_static = fit_rect_procrustes(tr_static_w, y_r2_u)
    q_r2_topo = fit_rect_procrustes(tr_topo_w, y_r2_u)
    q_r2_topo_s = fit_rect_procrustes(tr_topo_s_w, y_r2_u)
    q_r2_desc = fit_rect_procrustes(tr_desc_w, y_r2_u)
    out["recipe_subtracted_prose__native"] = _eval_native(unit(q_live_w @ q_r2), basis_r2)
    out["recipe_subtracted_prose__proj_hist"] = _eval_proj_hist(unit(q_live_w @ q_r2), mu_r2, basis_r2)
    out["recipe_subtracted_prose__fixed_query__native"] = _eval_native(unit(q_fixed_q_w @ q_r2), basis_r2)
    out["recipe_subtracted_prose__static_full__native"] = _eval_native(unit(q_static_w @ q_r2_static), basis_r2)
    out["recipe_subtracted_prose__topo_live__native"] = _eval_native(unit(q_topo_w @ q_r2_topo), basis_r2)
    out["recipe_subtracted_prose__topo_static_full__native"] = _eval_native(unit(q_topo_s_w @ q_r2_topo_s), basis_r2)
    out["recipe_subtracted_prose__desc__native"] = _eval_native(unit(q_desc_w @ q_r2_desc), basis_r2)

    # Contrast-specific label swap for Arm 2 (re-residualizes swapped full prose against recipe!)
    swap_r2 = np.empty((25, len(l9_group), 2), dtype=np.float32)
    for g_idx, (a, b) in enumerate(SITES):
        sw_pos = ref_pos.copy()
        sw_pos[ref_pos == a] = b
        sw_pos[ref_pos == b] = a
        h_sw = residualize_recipe_states(h_ref3[row_idx, sw_pos], h_recipe, k_rec=32, lam=LAM_REC)
        ys, _, _, bs = pca_chart(h_sw, h_probes, AXES_32)
        qs = fit_rect_procrustes(tr_live_w, unit(ys))
        ms = _eval_native(unit(q_live_w @ qs), bs)
        mask = l9_group == g_idx
        swap_r2[:, mask, :] = ms[:, mask, :]
    out["recipe_subtracted_prose__swap__native"] = swap_r2

    # ---- ARM 3: stripped_pos_prose_9 (rank-8 element x position) ----
    y_p9_9, _, mu_p9, basis_p9 = pca_chart(h_pos9, h_probes, 8)
    y_p9_tr = unit(y_p9_9[cell9])
    q_p9 = fit_rect_procrustes(tr_live_w, y_p9_tr)
    q_p9_static = fit_rect_procrustes(tr_static_w, y_p9_tr)
    q_p9_topo = fit_rect_procrustes(tr_topo_w, y_p9_tr)
    q_p9_desc = fit_rect_procrustes(tr_desc_w, y_p9_tr)
    out["stripped_pos_prose_9__native"] = _eval_native(unit(q_live_w @ q_p9), basis_p9)
    out["stripped_pos_prose_9__proj_hist"] = _eval_proj_hist(unit(q_live_w @ q_p9), mu_p9, basis_p9)
    out["stripped_pos_prose_9__fixed_query__native"] = _eval_native(unit(q_fixed_q_w @ q_p9), basis_p9)
    out["stripped_pos_prose_9__static_full__native"] = _eval_native(unit(q_static_w @ q_p9_static), basis_p9)
    out["stripped_pos_prose_9__topo_live__native"] = _eval_native(unit(q_topo_w @ q_p9_topo), basis_p9)
    out["stripped_pos_prose_9__desc__native"] = _eval_native(unit(q_desc_w @ q_p9_desc), basis_p9)

    swap_p9 = np.empty((25, len(l9_group), 2), dtype=np.float32)
    for g_idx, (a, b) in enumerate(SITES):
        sw_pos = ref_pos.copy()
        sw_pos[ref_pos == a] = b
        sw_pos[ref_pos == b] = a
        qs = fit_rect_procrustes(tr_live_w, unit(y_p9_9[ref_elem * 3 + sw_pos]))
        ms = _eval_native(unit(q_live_w @ qs), basis_p9)
        mask = l9_group == g_idx
        swap_p9[:, mask, :] = ms[:, mask, :]
    out["stripped_pos_prose_9__swap__native"] = swap_p9

    # ---- ARM 4: stripped_pos_only_3 (exact rank-2 familiar position plane) ----
    y_f3_3, _, mu_f3, basis_f3 = pca_chart(h_fam3, h_probes, 2)
    y_f3_tr = unit(y_f3_3[ref_pos])
    q_f3 = fit_rect_procrustes(tr_live_w, y_f3_tr)
    q_f3_static = fit_rect_procrustes(tr_static_w, y_f3_tr)
    q_f3_topo = fit_rect_procrustes(tr_topo_w, y_f3_tr)
    q_f3_topo_s = fit_rect_procrustes(tr_topo_s_w, y_f3_tr)
    q_f3_desc = fit_rect_procrustes(tr_desc_w, y_f3_tr)
    out["stripped_pos_only_3__native"] = _eval_native(unit(q_live_w @ q_f3), basis_f3)
    out["stripped_pos_only_3__proj_hist"] = _eval_proj_hist(unit(q_live_w @ q_f3), mu_f3, basis_f3)
    out["stripped_pos_only_3__fixed_query__native"] = _eval_native(unit(q_fixed_q_w @ q_f3), basis_f3)
    out["stripped_pos_only_3__static_full__native"] = _eval_native(unit(q_static_w @ q_f3_static), basis_f3)
    out["stripped_pos_only_3__topo_live__native"] = _eval_native(unit(q_topo_w @ q_f3_topo), basis_f3)
    out["stripped_pos_only_3__topo_static_full__native"] = _eval_native(unit(q_topo_s_w @ q_f3_topo_s), basis_f3)
    out["stripped_pos_only_3__desc__native"] = _eval_native(unit(q_desc_w @ q_f3_desc), basis_f3)

    swap_f3 = np.empty((25, len(l9_group), 2), dtype=np.float32)
    for g_idx, (a, b) in enumerate(SITES):
        sw_pos = ref_pos.copy()
        sw_pos[ref_pos == a] = b
        sw_pos[ref_pos == b] = a
        qs = fit_rect_procrustes(tr_live_w, unit(y_f3_3[sw_pos]))
        ms = _eval_native(unit(q_live_w @ qs), basis_f3)
        mask = l9_group == g_idx
        swap_f3[:, mask, :] = ms[:, mask, :]
    out["stripped_pos_only_3__swap__native"] = swap_f3

    # ---- ARM 5: pair_diff_l8_960 (strictly L8 960 within-scaffold partner differences -> rank-2 plane) ----
    pred_s_live, pred_d_live = fit_pair_diff_map(
        mol["l8p_live"], l8p_group, y_f3_3, mu_live, mol["q_live"], lam=LAM_DIFF
    )
    pred_s_fixq, _ = fit_pair_diff_map(
        mol["l8p_live"], l8p_group, y_f3_3, mu_live, mol["q_fixed"], lam=LAM_DIFF
    )
    pred_s_stat, _ = fit_pair_diff_map(
        mol["l8p_fixed"], l8p_group, y_f3_3, mu_static, mol["q_fixed"], lam=LAM_DIFF
    )
    pred_s_proc, _ = fit_pair_diff_map(
        mol["l8p_live"], l8p_group, y_f3_3, mu_live, mol["q_live"], pure_procrustes=True
    )
    pred_s_topo, pred_d_topo = fit_pair_diff_map(
        mol["l8p_topo_live"], l8p_group, y_f3_3, mu_topo, mol["q_topo_live"], lam=LAM_DIFF
    )
    pred_s_tstat, _ = fit_pair_diff_map(
        mol["l8p_topo_fixed"], l8p_group, y_f3_3, mu_topo_s, mol["q_topo_fixed"], lam=LAM_DIFF
    )
    pred_s_desc, _ = fit_pair_diff_map(
        l8p_desc_s, l8p_group, y_f3_3, mu_desc, q_desc_s, lam=LAM_DIFF, allow_zero_norm=True
    )
    out["pair_diff_l8_960__native"] = _eval_native(pred_s_live, basis_f3)
    out["pair_diff_l8_960__proj_hist"] = _eval_proj_hist(pred_s_live, mu_f3, basis_f3)
    out["pair_diff_l8_960__diff_upper__native"] = score_diff_margins(
        unit(pred_d_live @ basis_f3.T), native_axes, l9_group
    ).astype(np.float32)
    out["pair_diff_l8_960__pure_proc__native"] = _eval_native(pred_s_proc, basis_f3)
    out["pair_diff_l8_960__fixed_query__native"] = _eval_native(pred_s_fixq, basis_f3)
    out["pair_diff_l8_960__static_full__native"] = _eval_native(pred_s_stat, basis_f3)
    out["pair_diff_l8_960__topo_live__native"] = _eval_native(pred_s_topo, basis_f3)
    out["pair_diff_l8_960__topo_static_full__native"] = _eval_native(pred_s_tstat, basis_f3)
    out["pair_diff_l8_960__topo_diff_upper__native"] = score_diff_margins(
        unit(pred_d_topo @ basis_f3.T), native_axes, l9_group
    ).astype(np.float32)
    out["pair_diff_l8_960__desc__native"] = _eval_native(pred_s_desc, basis_f3, allow_zero=True)

    # Contrast-specific label swap for Arm 5
    swap_p5 = np.empty((25, len(l9_group), 2), dtype=np.float32)
    for g_idx, (a, b) in enumerate(SITES):
        sp = np.array([0, 1, 2], dtype=np.int32)
        sp[a], sp[b] = b, a
        ps_sw, _ = fit_pair_diff_map(
            mol["l8p_live"], l8p_group, y_f3_3, mu_live, mol["q_live"], lam=LAM_DIFF, site_perm=sp
        )
        ms = _eval_native(ps_sw, basis_f3)
        mask = l9_group == g_idx
        swap_p5[:, mask, :] = ms[:, mask, :]
    out["pair_diff_l8_960__swap__native"] = swap_p5

    # Oracle familiar ceiling at this layer (perfect knowledge of pos -> basis_f3)
    pair_sites = np.array([SITES[g] for g in l9_group]).reshape(-1)
    out["oracle_familiar__native"] = _eval_native(unit(y_f3_3[pair_sites]), basis_f3)

    if run_perms:
        # 999 permutations for primary Arms 2, 4, and 5 (scoring L9 8 unfamiliar sets on native_cos)
        ax_l9_r2 = native_axes[:8] @ basis_r2  # (8, 3, 32)
        ax_l9_f3 = native_axes[:8] @ basis_f3  # (8, 3, 2)
        rng_p = np.random.default_rng(SEED + 11)

        # Precompute ridge solver inverse for Arm 5 so 999 permutations run in <0.2s!
        xp_l8 = mol["l8p_live"].astype(np.float64).reshape(len(l8p_group), 2, -1)
        dx_l8 = xp_l8[:, 0] - xp_l8[:, 1]
        A_inv_dx = np.linalg.solve((dx_l8.T @ dx_l8) / float(len(dx_l8)) + LAM_DIFF * np.eye(512), dx_l8.T / float(len(dx_l8)))
        xq_c = mol["q_live"].astype(np.float64) - mu_live[None, :]
        dy_l8_base = y_f3_3[SITES[l8p_group, 0]] - y_f3_3[SITES[l8p_group, 1]]

        for arm_name in ("recipe_subtracted_prose", "stripped_pos_only_3", "pair_diff_l8_960"):
            null_ind_twice = np.empty((N_PERM, len(l9_group)), dtype=np.uint16)
            null_ass_twice = np.empty((N_PERM, len(l9_group)), dtype=np.uint16)
            for pi in range(N_PERM):
                if arm_name == "recipe_subtracted_prose":
                    perm = within_element_shuffle(rng_p, ref_elem)
                    qp = fit_rect_procrustes(tr_live_w, y_r2_u[perm])
                    pred_u = unit(q_live_w @ qp)
                    m = score_single_margins(pred_u, ax_l9_r2, l9_group)
                elif arm_name == "stripped_pos_only_3":
                    perm = within_element_shuffle(rng_p, ref_elem)
                    qp = fit_rect_procrustes(tr_live_w, y_f3_tr[perm])
                    pred_u = unit(q_live_w @ qp)
                    m = score_single_margins(pred_u, ax_l9_f3, l9_group)
                else:
                    flips = rng_p.choice(np.array([-1.0, 1.0]), size=len(l8p_group))
                    Mp = A_inv_dx @ (dy_l8_base * flips[:, None])
                    pred_u = unit(xq_c @ Mp)
                    m = score_single_margins(pred_u, ax_l9_f3, l9_group)
                null_ind_twice[pi] = np.rint(2.0 * credit(m).sum(axis=(0, 2))).astype(np.uint16)
                null_ass_twice[pi] = np.rint(2.0 * credit(m.sum(axis=2)).sum(axis=0)).astype(np.uint16)
            out[f"{arm_name}__null_ind_twice"] = null_ind_twice
            out[f"{arm_name}__null_ass_twice"] = null_ass_twice

    return out


def run_steering_for_cut(
    model,
    tok,
    h_steer_3: np.ndarray,     # (4095, 3, D) full reordered prose + suffix
    h_rec_steer: np.ndarray,   # (4095, D) recipe_only + suffix
    h_pos9_steer: np.ndarray,  # (9, D) stripped 9 + suffix
    h_fam3_steer: np.ndarray,  # (3, D) oracle familiar 3 + suffix
    mol: dict[str, np.ndarray],
    texts: dict,
    cut: int,
    full_suite: bool,
    device: str,
    batch_size: int = 128,
) -> dict:
    """Live causal steering at layer `cut` into blank neutral prompt across composition-cancellation arms."""
    ref_pos = mol["ref_pos"] - 2
    ref_elem = mol["ref_elem"]
    l8p_group = mol["l8p_group"]
    l9_group = mol["l9_group"]
    n_refs = len(ref_pos)
    row_idx = np.arange(n_refs)
    cell9 = ref_elem * 3 + ref_pos

    tr_live_32, q_live_32, _, _ = pca_chart(mol["ref_live"], mol["q_live"], AXES_32)
    tr_live_32u, q_live_32u = unit(tr_live_32), unit(q_live_32)
    tr_live_w, q_live_w = whiten_train_query(mol["ref_live"], mol["q_live"], LAM_X)
    _, q_fixed_q_w = whiten_train_query(mol["ref_live"], mol["q_fixed"], LAM_X)
    tr_static_w, q_static_w = whiten_train_query(mol["ref_fixed"], mol["q_fixed"], LAM_X)
    tr_topo_w, q_topo_w = whiten_train_query(mol["ref_topo_live"], mol["q_topo_live"], LAM_X)
    tr_topo_s_w, q_topo_s_w = whiten_train_query(mol["ref_topo_fixed"], mol["q_topo_fixed"], LAM_X)
    tr_desc_s, q_desc_s = standardize_desc(mol["ref_desc"], mol["q_desc"])
    tr_desc_w, q_desc_w = whiten_train_query(tr_desc_s, q_desc_s, LAM_X)
    _, l8p_desc_s = standardize_desc(mol["ref_desc"], mol["l8p_desc"])
    mu_live = mol["ref_live"].astype(np.float64).mean(axis=0)
    mu_static = mol["ref_fixed"].astype(np.float64).mean(axis=0)
    mu_topo = mol["ref_topo_live"].astype(np.float64).mean(axis=0)
    mu_topo_s = mol["ref_topo_fixed"].astype(np.float64).mean(axis=0)
    mu_desc = tr_desc_s.mean(axis=0)

    def _decode(u_hat: np.ndarray, mu: np.ndarray, basis: np.ndarray, rad: float) -> np.ndarray:
        return (mu[None, :] + rad * (u_hat @ basis.T)).astype(np.float32)

    patches: dict[str, np.ndarray] = {}

    # Arm 1: baseline_full_prose_32d (exact M2D-L11 replay) & Arm 1b: matched_full_prose_whitened
    h_ref = h_steer_3[row_idx, ref_pos]
    y_b1, _, mu_b1, basis_b1 = pca_chart(h_ref, h_fam3_steer, AXES_32)
    r_b1 = float(np.linalg.norm(y_b1, axis=1).mean())
    y_b1_u = unit(y_b1)
    q_b1 = fit_rect_procrustes(tr_live_32u, y_b1_u)
    q_b1_w = fit_rect_procrustes(tr_live_w, y_b1_u)
    patches["baseline_full_prose_32d"] = _decode(unit(q_live_32u @ q_b1), mu_b1, basis_b1, r_b1)
    patches["matched_full_prose_whitened"] = _decode(unit(q_live_w @ q_b1_w), mu_b1, basis_b1, r_b1)

    # Arm 2: recipe_subtracted_prose
    h_resid = residualize_recipe_states(h_ref, h_rec_steer, k_rec=32, lam=LAM_REC)
    y_r2, _, mu_r2, basis_r2 = pca_chart(h_resid, h_fam3_steer, AXES_32)
    r_r2 = float(np.linalg.norm(y_r2, axis=1).mean())
    y_r2_u = unit(y_r2)
    q_r2 = fit_rect_procrustes(tr_live_w, y_r2_u)
    patches["recipe_subtracted_prose"] = _decode(unit(q_live_w @ q_r2), mu_r2, basis_r2, r_r2)

    # Arm 3: stripped_pos_prose_9 (included on BOTH cut7 and cut14!)
    y_p9, _, mu_p9, basis_p9 = pca_chart(h_pos9_steer, h_fam3_steer, 8)
    r_p9 = float(np.linalg.norm(y_p9, axis=1).mean())
    q_p9 = fit_rect_procrustes(tr_live_w, unit(y_p9[cell9]))
    patches["stripped_pos_prose_9"] = _decode(unit(q_live_w @ q_p9), mu_p9, basis_p9, r_p9)

    # Arm 4: stripped_pos_only_3 (exact rank-2 oracle_familiar plane)
    y_f3, _, mu_f3, basis_f3 = pca_chart(h_fam3_steer, h_fam3_steer, 2)
    r_f3 = float(np.linalg.norm(y_f3, axis=1).mean())
    y_f3_tr = unit(y_f3[ref_pos])
    q_f3 = fit_rect_procrustes(tr_live_w, y_f3_tr)
    patches["stripped_pos_only_3"] = _decode(unit(q_live_w @ q_f3), mu_f3, basis_f3, r_f3)

    # Arm 5: pair_diff_l8_960 (strictly L8 960 within-scaffold partner differences -> rank-2 oracle plane)
    ps_live, _ = fit_pair_diff_map(mol["l8p_live"], l8p_group, y_f3, mu_live, mol["q_live"], lam=LAM_DIFF)
    patches["pair_diff_l8_960"] = _decode(ps_live, mu_f3, basis_f3, r_f3)

    # Oracle familiar-state ceiling on exact same rank-2 shell (3 unique vectors)
    oracle_3 = _decode(unit(y_f3), mu_f3, basis_f3, r_f3)

    # Full control suite on primary cut7 (compact controls on diagnostic cut14)
    rng = np.random.default_rng(SEED + 200 + cut)
    if full_suite:
        # Arm 2 controls: fixed_query, static_full, topo_live, topo_static_full, desc, 4 shuffles, swap
        patches["recipe_subtracted_prose__fixed_query"] = _decode(unit(q_fixed_q_w @ q_r2), mu_r2, basis_r2, r_r2)
        patches["recipe_subtracted_prose__static_full"] = _decode(
            unit(q_static_w @ fit_rect_procrustes(tr_static_w, y_r2_u)), mu_r2, basis_r2, r_r2
        )
        patches["recipe_subtracted_prose__topo_live"] = _decode(
            unit(q_topo_w @ fit_rect_procrustes(tr_topo_w, y_r2_u)), mu_r2, basis_r2, r_r2
        )
        patches["recipe_subtracted_prose__topo_static_full"] = _decode(
            unit(q_topo_s_w @ fit_rect_procrustes(tr_topo_s_w, y_r2_u)), mu_r2, basis_r2, r_r2
        )
        patches["recipe_subtracted_prose__desc"] = _decode(
            unit(q_desc_w @ fit_rect_procrustes(tr_desc_w, y_r2_u)), mu_r2, basis_r2, r_r2
        )
        for si in range(N_SHUFFLE_STEER):
            perm = within_element_shuffle(rng, ref_elem)
            patches[f"recipe_subtracted_prose__shuffle_{si}"] = _decode(
                unit(q_live_w @ fit_rect_procrustes(tr_live_w, y_r2_u[perm])), mu_r2, basis_r2, r_r2
            )
        sw_r2 = np.empty((2 * len(l9_group), h_ref.shape[1]), dtype=np.float32)
        for g_idx, (a, b) in enumerate(SITES):
            sw_pos = ref_pos.copy()
            sw_pos[ref_pos == a] = b
            sw_pos[ref_pos == b] = a
            h_sw = residualize_recipe_states(h_steer_3[row_idx, sw_pos], h_rec_steer, k_rec=32, lam=LAM_REC)
            ys, _, mus, bs = pca_chart(h_sw, h_fam3_steer, AXES_32)
            rs = float(np.linalg.norm(ys, axis=1).mean())
            ps = _decode(unit(q_live_w @ fit_rect_procrustes(tr_live_w, unit(ys))), mus, bs, rs).reshape(len(l9_group), 2, -1)
            mask = l9_group == g_idx
            sw_r2.reshape(len(l9_group), 2, -1)[mask] = ps[mask]
        patches["recipe_subtracted_prose__swap"] = sw_r2

        # Arm 4 controls: fixed_query, static_full, topo_live, topo_static_full, desc, 4 shuffles, swap
        patches["stripped_pos_only_3__fixed_query"] = _decode(unit(q_fixed_q_w @ q_f3), mu_f3, basis_f3, r_f3)
        patches["stripped_pos_only_3__static_full"] = _decode(
            unit(q_static_w @ fit_rect_procrustes(tr_static_w, y_f3_tr)), mu_f3, basis_f3, r_f3
        )
        patches["stripped_pos_only_3__topo_live"] = _decode(
            unit(q_topo_w @ fit_rect_procrustes(tr_topo_w, y_f3_tr)), mu_f3, basis_f3, r_f3
        )
        patches["stripped_pos_only_3__topo_static_full"] = _decode(
            unit(q_topo_s_w @ fit_rect_procrustes(tr_topo_s_w, y_f3_tr)), mu_f3, basis_f3, r_f3
        )
        patches["stripped_pos_only_3__desc"] = _decode(
            unit(q_desc_w @ fit_rect_procrustes(tr_desc_w, y_f3_tr)), mu_f3, basis_f3, r_f3
        )
        for si in range(N_SHUFFLE_STEER):
            perm = within_element_shuffle(rng, ref_elem)
            patches[f"stripped_pos_only_3__shuffle_{si}"] = _decode(
                unit(q_live_w @ fit_rect_procrustes(tr_live_w, y_f3_tr[perm])), mu_f3, basis_f3, r_f3
            )
        sw_f3 = np.empty((2 * len(l9_group), h_ref.shape[1]), dtype=np.float32)
        for g_idx, (a, b) in enumerate(SITES):
            sw_pos = ref_pos.copy()
            sw_pos[ref_pos == a] = b
            sw_pos[ref_pos == b] = a
            ps = _decode(
                unit(q_live_w @ fit_rect_procrustes(tr_live_w, unit(y_f3[sw_pos]))), mu_f3, basis_f3, r_f3
            ).reshape(len(l9_group), 2, -1)
            mask = l9_group == g_idx
            sw_f3.reshape(len(l9_group), 2, -1)[mask] = ps[mask]
        patches["stripped_pos_only_3__swap"] = sw_f3

        # Arm 5 controls: fixed_query, static_full, pure_proc, topo_live, topo_static_full, desc, 4 shuffles, swap
        ps_fixq, _ = fit_pair_diff_map(mol["l8p_live"], l8p_group, y_f3, mu_live, mol["q_fixed"], lam=LAM_DIFF)
        ps_stat, _ = fit_pair_diff_map(mol["l8p_fixed"], l8p_group, y_f3, mu_static, mol["q_fixed"], lam=LAM_DIFF)
        ps_proc, _ = fit_pair_diff_map(mol["l8p_live"], l8p_group, y_f3, mu_live, mol["q_live"], pure_procrustes=True)
        ps_topo, _ = fit_pair_diff_map(mol["l8p_topo_live"], l8p_group, y_f3, mu_topo, mol["q_topo_live"], lam=LAM_DIFF)
        ps_tstat, _ = fit_pair_diff_map(mol["l8p_topo_fixed"], l8p_group, y_f3, mu_topo_s, mol["q_topo_fixed"], lam=LAM_DIFF)
        ps_desc, _ = fit_pair_diff_map(
            l8p_desc_s, l8p_group, y_f3, mu_desc, q_desc_s, lam=LAM_DIFF, allow_zero_norm=True
        )
        patches["pair_diff_l8_960__fixed_query"] = _decode(ps_fixq, mu_f3, basis_f3, r_f3)
        patches["pair_diff_l8_960__static_full"] = _decode(ps_stat, mu_f3, basis_f3, r_f3)
        patches["pair_diff_l8_960__pure_proc"] = _decode(ps_proc, mu_f3, basis_f3, r_f3)
        patches["pair_diff_l8_960__topo_live"] = _decode(ps_topo, mu_f3, basis_f3, r_f3)
        patches["pair_diff_l8_960__topo_static_full"] = _decode(ps_tstat, mu_f3, basis_f3, r_f3)
        patches["pair_diff_l8_960__desc"] = _decode(ps_desc, mu_f3, basis_f3, r_f3)
        for si in range(N_SHUFFLE_STEER):
            flips = rng.choice(np.array([-1.0, 1.0]), size=len(l8p_group))
            ps_sh, _ = fit_pair_diff_map(
                mol["l8p_live"], l8p_group, y_f3, mu_live, mol["q_live"], lam=LAM_DIFF, sign_flips=flips
            )
            patches[f"pair_diff_l8_960__shuffle_{si}"] = _decode(ps_sh, mu_f3, basis_f3, r_f3)
        sw_p5 = np.empty((2 * len(l9_group), h_ref.shape[1]), dtype=np.float32)
        for g_idx, (a, b) in enumerate(SITES):
            sp = np.array([0, 1, 2], dtype=np.int32)
            sp[a], sp[b] = b, a
            ps_sw, _ = fit_pair_diff_map(
                mol["l8p_live"], l8p_group, y_f3, mu_live, mol["q_live"], lam=LAM_DIFF, site_perm=sp
            )
            p_dec = _decode(ps_sw, mu_f3, basis_f3, r_f3).reshape(len(l9_group), 2, -1)
            mask = l9_group == g_idx
            sw_p5.reshape(len(l9_group), 2, -1)[mask] = p_dec[mask]
        patches["pair_diff_l8_960__swap"] = sw_p5
    else:
        # Compact diagnostic controls on cut14
        flips = rng.choice(np.array([-1.0, 1.0]), size=len(l8p_group))
        ps_sh, _ = fit_pair_diff_map(
            mol["l8p_live"], l8p_group, y_f3, mu_live, mol["q_live"], lam=LAM_DIFF, sign_flips=flips
        )
        patches["pair_diff_l8_960__shuffle_0"] = _decode(ps_sh, mu_f3, basis_f3, r_f3)
        sw_p5 = np.empty((2 * len(l9_group), h_ref.shape[1]), dtype=np.float32)
        for g_idx, (a, b) in enumerate(SITES):
            sp = np.array([0, 1, 2], dtype=np.int32)
            sp[a], sp[b] = b, a
            ps_sw, _ = fit_pair_diff_map(
                mol["l8p_live"], l8p_group, y_f3, mu_live, mol["q_live"], lam=LAM_DIFF, site_perm=sp
            )
            p_dec = _decode(ps_sw, mu_f3, basis_f3, r_f3).reshape(len(l9_group), 2, -1)
            mask = l9_group == g_idx
            sw_p5.reshape(len(l9_group), 2, -1)[mask] = p_dec[mask]
        patches["pair_diff_l8_960__swap"] = sw_p5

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

    arm_names = list(patches.keys())
    results_mean, results_sum = [], []
    for arm in arm_names:
        t0 = time.monotonic()
        m_lp, s_lp = score_steering_continuations(
            model, tok, neutral, all_conts, cut, patches[arm], device, batch_size=batch_size
        )
        results_mean.append(m_lp)
        results_sum.append(s_lp)
        print(f"  steer cut={cut} arm={arm} done in {time.monotonic()-t0:.1f}s", flush=True)

    return {
        "cut": cut,
        "r_b1": r_b1,
        "r_r2": r_r2,
        "r_f3": r_f3,
        "set_slices": set_slices,
        "continuations": all_conts,
        "unpatched_mean_lp": unpatched_mean[0],
        "unpatched_sum_lp": unpatched_sum[0],
        "oracle_3_mean_lp": oracle_mean3,
        "oracle_3_sum_lp": oracle_sum3,
        "arms": arm_names,
        "mean_lp": np.stack(results_mean, axis=0),
        "sum_lp": np.stack(results_sum, axis=0),
    }


def run_model(bundle_dir: Path, size: str, out_dir: Path, device: str, batch_size: int) -> dict:
    import torch

    t_start = time.monotonic()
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

    parity_checks = {}
    for cut in LAYERS_STEER:
        parity_checks[str(cut)] = check_steering_parity(model, tok, texts["neutral_prefix"], cut, device)
    print("Steering parity checks PASSED:", parity_checks, flush=True)

    # 1. Extract Part A alignment hidden states at L21, L14, L7:
    ref_flat = [s for trio in texts["ref_variants"] for s in trio]  # 12,285
    rec_only = texts["ref_recipe_only"]                             # 4,095
    pos9 = texts["stripped_pos_9"]                                  # 9
    l9_flat = [s for k in texts["l9_order"][:8] for s in texts["l9_wordings"][k]]  # 24
    ex_flat = texts["l9_wordings"]["example"]                                      # 3
    fam_flat = texts["familiar"]                                                   # 3
    l10_flat = [s for k in texts["l10_order"] for s in texts["l10_wordings"][k]]   # 45
    probes_75 = l9_flat + ex_flat + fam_flat + l10_flat
    assert len(probes_75) == 75

    t0 = time.monotonic()
    print(f"Extracting alignment hidden states ({len(ref_flat)+len(rec_only)+len(pos9)+len(probes_75)} texts)...", flush=True)
    h_ref_all = extract_last_states(model, tok, ref_flat, LAYERS_ALIGN, device, batch_size)
    h_rec_all = extract_last_states(model, tok, rec_only, LAYERS_ALIGN, device, batch_size)
    h_p9_all = extract_last_states(model, tok, pos9, LAYERS_ALIGN, device, batch_size)
    h_pr_all = extract_last_states(model, tok, probes_75, LAYERS_ALIGN, device, batch_size)
    print(f"Alignment extraction done in {time.monotonic()-t0:.1f}s", flush=True)

    align_arrays: dict[str, np.ndarray] = {}
    for L in LAYERS_ALIGN:
        hr3 = h_ref_all[L].reshape(4095, 3, -1)
        h_fam3 = h_pr_all[L][27:30]
        res_L = build_alignment_arms_for_layer(
            hr3, h_rec_all[L], h_p9_all[L], h_fam3, h_pr_all[L], mol, run_perms=(L in (21, 14))
        )
        for k, v in res_L.items():
            align_arrays[f"L{L}__{k}"] = v
        print(f"Alignment scoring L{L} done", flush=True)

    # Free alignment states before steering extraction
    del h_ref_all, h_rec_all, h_p9_all, h_pr_all

    # 2. Extract steering calibration hidden states at cut7 and cut14 (+ STEERING_SUFFIX)
    suffix = texts["steering_suffix"]
    steer_ref_flat = [s + suffix for s in ref_flat]
    steer_rec_only = [s + suffix for s in rec_only]
    steer_pos9 = texts["stripped_pos_9_steer_prompts"]
    steer_fam3 = texts["oracle_familiar_prompts"]

    t0 = time.monotonic()
    print("Extracting steering calibration states at cut7 and cut14...", flush=True)
    hs_ref = extract_last_states(model, tok, steer_ref_flat, LAYERS_STEER, device, batch_size)
    hs_rec = extract_last_states(model, tok, steer_rec_only, LAYERS_STEER, device, batch_size)
    hs_p9 = extract_last_states(model, tok, steer_pos9, LAYERS_STEER, device, batch_size)
    hs_fam3 = extract_last_states(model, tok, steer_fam3, LAYERS_STEER, device, batch_size)
    print(f"Steering calibration extraction done in {time.monotonic()-t0:.1f}s", flush=True)

    steer_arrays: dict[str, np.ndarray] = {}
    steer_meta: dict[str, dict] = {}
    for cut in LAYERS_STEER:
        sc = run_steering_for_cut(
            model,
            tok,
            hs_ref[cut].reshape(4095, 3, -1),
            hs_rec[cut],
            hs_p9[cut],
            hs_fam3[cut],
            mol,
            texts,
            cut,
            full_suite=(cut == 7),
            device=device,
            batch_size=batch_size,
        )
        steer_meta[f"cut{cut}"] = {
            "cut": sc["cut"],
            "r_b1": sc["r_b1"],
            "r_r2": sc["r_r2"],
            "r_f3": sc["r_f3"],
            "set_slices": sc["set_slices"],
            "continuations": sc["continuations"],
            "arms": sc["arms"],
        }
        steer_arrays[f"cut{cut}__unpatched_mean_lp"] = sc["unpatched_mean_lp"]
        steer_arrays[f"cut{cut}__unpatched_sum_lp"] = sc["unpatched_sum_lp"]
        steer_arrays[f"cut{cut}__oracle_3_mean_lp"] = sc["oracle_3_mean_lp"]
        steer_arrays[f"cut{cut}__oracle_3_sum_lp"] = sc["oracle_3_sum_lp"]
        steer_arrays[f"cut{cut}__mean_lp"] = sc["mean_lp"]
        steer_arrays[f"cut{cut}__sum_lp"] = sc["sum_lp"]

    out_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out_dir / "part_a_align.npz", **align_arrays)
    np.savez_compressed(out_dir / "part_c_steer.npz", **steer_arrays)
    meta = {
        "size": size,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "bundle_lock": lock,
        "parity_checks": parity_checks,
        "steer_meta": steer_meta,
        "elapsed_s": time.monotonic() - t_start,
    }
    with (out_dir / "run_meta.json").open("x") as f:
        json.dump(meta, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")
    print(f"=== Model {size}B complete in {meta['elapsed_s']:.1f}s -> {out_dir} ===", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--sizes", nargs="+", default=["1.5", "7"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    for sz in args.sizes:
        run_model(args.bundle_dir, sz, args.out_dir / f"qwen_{sz}", args.device, args.batch_size)


if __name__ == "__main__":
    main()

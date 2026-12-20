"""M2D-L19A GPU runner: Instruction-tuned wording-blind closed-loop free generation & forced-choice transfer."""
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

SEED = 20261223
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
SITE_NAMES = ("ortho", "meta", "para")
LAM_DIFF = 0.05          # Exact historical M2D-L13..L18 ridge regularization
DEFAULT_BATCH_SIZE = 60  # Exact divisor of 1,800 (30 tiles), 360 (6 tiles), and 3 (20 oracle copies)
N_SHUFFLE = 4
TAU_PRIMARY = 10.0
ALPHA_PRIMARY = 0.75     # Primary norm-preserved operating scale from M2D-L18
ALPHA_DIAG = 1.0         # Secondary calibration-grounded sensitivity diagnostic
GAMMA_MAX = 4.0
MAX_NEW_TOKENS = 28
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


def build_l19a_mol_views(mol: dict[str, np.ndarray]) -> dict:
    ref_d, l8p_d = standardize_desc(mol["ref_desc"], mol["l8p_desc"])
    _, q16_d = standardize_desc(mol["ref_desc"], mol["q16_desc"])
    return {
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
            "topo_static_e2e": (
                mol["l8p_topo_static_e2e"].astype(np.float64),
                mol["ref_topo_static_e2e"].astype(np.float64).mean(axis=0),
                mol["q16_topo_static_e2e"].astype(np.float64),
                False,
            ),
            "desc_15d": (l8p_d, ref_d.mean(axis=0), q16_d, True),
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


def get_eos_token_ids(model, tok) -> tuple[set[int], int]:
    eos_set: set[int] = set()
    if tok.eos_token_id is not None:
        eos_set.add(int(tok.eos_token_id))
    gcfg = getattr(model, "generation_config", None)
    g_eos = getattr(gcfg, "eos_token_id", None)
    if isinstance(g_eos, int):
        eos_set.add(int(g_eos))
    elif isinstance(g_eos, (list, tuple)):
        for x in g_eos:
            eos_set.add(int(x))
    if not eos_set:
        raise ValueError("Tokenizer/model missing eos_token_id")
    pad_eos = int(tok.eos_token_id) if tok.eos_token_id is not None else min(eos_set)
    return eos_set, pad_eos


def render_chat_prefix(tok, system_prompt: str, user_msg: str) -> tuple[str, list[int]]:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids_enc = tok.encode(rendered, add_special_tokens=False)
    tpl_out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    ids_tpl = list(tpl_out["input_ids"]) if hasattr(tpl_out, "keys") else list(tpl_out)
    if ids_enc != ids_tpl:
        raise ValueError("Chat template tokenize=True disagreed with encode(tokenize=False, add_special_tokens=False)")
    return rendered, ids_enc


def verify_and_build_chat_specs(tok, texts_l19a: dict) -> dict:
    sys_p = texts_l19a["system_prompt"]
    cal = texts_l19a["calibration"]
    fc = texts_l19a["forced_choice"]

    p_neu, pb_ids = render_chat_prefix(tok, sys_p, cal["neutral_user"])
    p_fams: list[str] = []
    fb_ids_list: list[list[int]] = []
    for fu in cal["familiar_users"]:
        pf, fid = render_chat_prefix(tok, sys_p, fu)
        p_fams.append(pf)
        fb_ids_list.append(fid)

    atlas_clause_lens: list[int] = []
    for c in cal["generic_atlas_clauses"]:
        c_ids = tok.encode(c, add_special_tokens=False)
        if not c_ids:
            raise ValueError(f"Empty generic atlas clause: {c!r}")
        if tok.encode(p_neu + c, add_special_tokens=False) != pb_ids + c_ids:
            raise ValueError(f"BPE drift on neutral generic atlas clause: {c!r}")
        for fi, pf in enumerate(p_fams):
            if tok.encode(pf + c, add_special_tokens=False) != fb_ids_list[fi] + c_ids:
                raise ValueError(f"BPE drift on fam[{fi}] generic atlas clause: {c!r}")
        atlas_clause_lens.append(len(c_ids))

    # Forced-choice continuation specs: patch strictly on assistant response tokens (patch_pos = pb_len = assist_start)
    specs_post: list[dict] = []
    set_slices: dict[str, list[int]] = {}
    idx = 0
    for sname in fc["set_order"]:
        for ci, cont in enumerate(fc["continuations"][sname]):
            c_ids = tok.encode(cont, add_special_tokens=False)
            f_ids = tok.encode(p_neu + cont, add_special_tokens=False)
            if f_ids != pb_ids + c_ids:
                raise ValueError(f"BPE drift on forced-choice continuation {sname}[{ci}]: {cont!r}")
            specs_post.append(
                {
                    "full_ids": f_ids,
                    "patch_pos": len(pb_ids),        # assist_start (strictly post-header!)
                    "score_start_tail": len(pb_ids),
                    "score_start_full": len(pb_ids),
                    "set_name": sname,
                }
            )
        set_slices[sname] = [idx, idx + 3]
        idx += 3

    # Free-generation prompts: verify zero BPE drift between chat prefix and assistant lead-in
    fg_rendered: dict[str, dict] = {}
    for fg_name, fg_cfg in texts_l19a["free_gen_prompts"].items():
        p_fg, p_fg_ids = render_chat_prefix(tok, sys_p, fg_cfg["user"])
        lead_in = fg_cfg["lead_in"]
        l_ids = tok.encode(lead_in, add_special_tokens=False)
        if not l_ids:
            raise ValueError(f"Free-gen prompt {fg_name} must have a non-empty lead_in for dyn_post_only")
        full_prompt_ids = tok.encode(p_fg + lead_in, add_special_tokens=False)
        if full_prompt_ids != p_fg_ids + l_ids:
            raise ValueError(f"BPE drift on free-gen prompt {fg_name}")
        fg_rendered[fg_name] = {
            "user": fg_cfg["user"],
            "lead_in": lead_in,
            "wording_blind": bool(fg_cfg["wording_blind"]),
            "chat_prefix": p_fg,
            "prompt_str": p_fg + lead_in,
            "prompt_ids": full_prompt_ids,
            "assist_start": len(p_fg_ids),
            "lead_len": len(l_ids),
        }

    return {
        "p_neu": p_neu,
        "p_fams": p_fams,
        "pb_ids": pb_ids,
        "pb_len": len(pb_ids),
        "fb_lens": [len(x) for x in fb_ids_list],
        "header_end_tok": tok.decode([pb_ids[-1]]),
        "atlas_clause_lens": atlas_clause_lens,
        "specs_post": specs_post,
        "set_slices": set_slices,
        "fg_prompts": fg_rendered,
    }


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


def build_chat_frame_atlas(model, tok, texts_l19a: dict, tok_info: dict, layer: int, device: str) -> dict:
    p_neu = tok_info["p_neu"]
    p_fams = tok_info["p_fams"]
    pb_len = tok_info["pb_len"]
    fb_lens = tok_info["fb_lens"]

    h_neu_list: list[np.ndarray] = []
    h_fam_list: list[np.ndarray] = []
    tok_labels: list[str] = []
    is_post_header: list[bool] = []

    # m = 0: assistant turn-header end token (strictly masked to weight 0.0 in dyn_post_only)
    h_n0 = extract_seq_states(model, tok, p_neu, layer, device)[-1]
    h_f0 = np.stack([extract_seq_states(model, tok, pf, layer, device)[-1] for pf in p_fams], axis=0)
    h_neu_list.append(h_n0)
    h_fam_list.append(h_f0)
    tok_labels.append("HEADER::END")
    is_post_header.append(False)

    # m >= 1: strictly assistant response tokens from the 8 spatial-word-free generic clauses
    for ci, clause in enumerate(texts_l19a["calibration"]["generic_atlas_clauses"]):
        c_ids = tok.encode(clause, add_special_tokens=False)
        hn = extract_seq_states(model, tok, p_neu + clause, layer, device)[pb_len:]
        hfs = [extract_seq_states(model, tok, pf + clause, layer, device)[fb_lens[fi]:] for fi, pf in enumerate(p_fams)]
        if hn.shape[0] != len(c_ids):
            raise RuntimeError(f"Unexpected neutral clause length: {hn.shape[0]} vs {len(c_ids)}")
        for fi, hf in enumerate(hfs):
            if hf.shape[0] != len(c_ids):
                raise RuntimeError(f"Unexpected fam[{fi}] clause length: {hf.shape[0]} vs {len(c_ids)}")
        for ti, tid in enumerate(c_ids):
            h_neu_list.append(hn[ti])
            h_fam_list.append(np.stack([hf[ti] for hf in hfs], axis=0))
            tok_labels.append(f"c{ci}:{ti}:{tok.decode([tid])!r}")
            is_post_header.append(True)

    h_neu_raw = np.stack(h_neu_list, axis=0).astype(np.float64)
    h_fam_raw = np.stack(h_fam_list, axis=0).astype(np.float64)

    valid_idxs: list[int] = []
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

    is_post_v = np.array([is_post_header[m] for m in valid_idxs], dtype=bool)
    if int(is_post_v.sum()) < 8:
        raise RuntimeError(f"Too few conditioned post-header atlas entries: {int(is_post_v.sum())}")

    h_neu_v = h_neu_raw[valid_idxs]
    # Center keys strictly on the active post-header atlas mean so header state never shifts routing keys
    h_neu_mean = h_neu_v[is_post_v].mean(axis=0)
    keys_unit = unit_or_zero(h_neu_v - h_neu_mean[None, :])
    if np.any(np.linalg.norm(keys_unit[is_post_v], axis=-1) <= 1e-6):
        raise RuntimeError("Degenerate post-header routing key encountered")
    labels_v = [tok_labels[m] for m in valid_idxs]

    y_all = np.stack(y_list, axis=0).astype(np.float64)
    basis_all = np.stack(basis_list, axis=0).astype(np.float64)
    rad_all = np.array(rad_list, dtype=np.float64)
    hc_all = np.stack(hc_list, axis=0).astype(np.float64)
    B_scaled = (rad_all[:, None, None] * np.transpose(basis_all, (0, 2, 1))).astype(np.float32)

    header_valid = 0 in valid_idxs
    header_rad = float(rad_all[0]) if header_valid else None

    # Norm-preserved post-header mean plane (averaged over is_post_header, rescaled to mean post-header radius)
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
        "header_valid": header_valid,
        "header_rad": header_rad,
        "labels": labels_v,
        "is_post_header": is_post_v,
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


def compute_routing_and_gamma(
    h_neu_post: np.ndarray,
    atlas: dict,
    *,
    tau: float = TAU_PRIMARY,
    post_only: bool = True,
    gamma_max: float = GAMMA_MAX,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Compute centered neutral cosine softmax weights W (T, M_v) and calibration-only norm factor gamma (T,)."""
    q_unit = unit(h_neu_post.astype(np.float64) - atlas["h_neu_mean"][None, :])
    cos_m = q_unit @ atlas["keys_unit"].T  # (T, M_v)
    logits = tau * cos_m
    if post_only:
        mask = atlas["is_post_header"]
        logits = np.where(mask[None, :], logits, -1e9)
    logits = logits - logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits)
    if post_only:
        ex = np.where(atlas["is_post_header"][None, :], ex, 0.0)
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


def check_parity_for_layer(model, tok, chat_neutral_prefix: str, layer: int, device: str) -> dict:
    import torch

    prefix_ids = tok.encode(chat_neutral_prefix, add_special_tokens=False)
    patch_pos = len(prefix_ids)  # assist_start (strictly post-header!)
    suffix_a = tok.encode("The two groups occupy adjacent carbons of the ring.", add_special_tokens=False)
    suffix_b = tok.encode("The two groups occupy opposite carbons of the ring.", add_special_tokens=False)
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
    """Score unpatched, oracle (3-row tiled), or molecular arms; returns exact full-dataset mean field norm."""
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
) -> tuple:
    """Exact rank-2 GPU evaluation of dyn_post_only norm-preserved frame transport with optional norm capture."""
    import torch
    import torch.nn.functional as F

    n_c = len(specs)
    n_q = int(u_all.shape[1])
    if n_q % batch_size != 0:
        raise ValueError(f"n_q={n_q} must be exact multiple of batch_size={batch_size}")

    u_t = torch.tensor(u_all, dtype=torch.float32, device=device)    # (M_v, n_q, 2)
    B_t = torch.tensor(B_scaled, dtype=torch.float32, device=device)  # (M_v, 2, D)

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

            W_t = torch.tensor(w_by_cont[ci], dtype=torch.float32, device=device)      # (T_post, M_v)
            G_t = torch.tensor(gamma_by_cont[ci], dtype=torch.float32, device=device)  # (T_post,)
            WG_t = W_t * G_t[:, None]
            c_norms = np.empty((n_q, W_t.shape[0]), dtype=np.float32) if return_norms else None

            for s0 in range(0, n_q, batch_size):
                s1 = s0 + batch_size
                field_b = alpha * torch.einsum("tm,mbk,mkd->btd", WG_t, u_t[:, s0:s1, :], B_t)
                nrms = field_b.norm(dim=-1)
                if c_norms is not None:
                    c_norms[s0:s1] = nrms.cpu().numpy()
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Score constant post-header direction scaled to exact realized per-(mol, tok) L2 norms of dyn_post_only."""
    import torch
    import torch.nn.functional as F

    n_c = len(specs)
    n_q = int(const_dir_unit.shape[0])
    if n_q % batch_size != 0:
        raise ValueError(f"n_q={n_q} must be exact multiple of batch_size={batch_size}")

    dir_t = torch.tensor(const_dir_unit, dtype=torch.float32, device=device)  # (n_q, D)
    dir_nonzero = dir_t.norm(dim=-1) > 1e-6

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

            tn_all = target_norms_by_cont[ci]
            for s0 in range(0, n_q, batch_size):
                s1 = s0 + batch_size
                tn_b = torch.tensor(tn_all[s0:s1], dtype=torch.float32, device=device)
                field_b = dir_t[s0:s1, None, :] * tn_b[:, :, None]
                nz = dir_nonzero[s0:s1]
                if bool(nz.any()):
                    err = float((field_b[nz].norm(dim=-1) - tn_b[nz]).abs().max().item())
                    if err > max_norm_err:
                        max_norm_err = err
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


def decode_before_eos(tok, gen_ids: np.ndarray, eos_ids: set[int]) -> tuple[list[str], float, float]:
    texts: list[str] = []
    lens: list[int] = []
    n_stopped = 0
    for row in gen_ids:
        rlist = row.tolist()
        cut = len(rlist)
        for idx, tid in enumerate(rlist):
            if int(tid) in eos_ids:
                cut = idx
                n_stopped += 1
                break
        lens.append(cut)
        texts.append(tok.decode(rlist[:cut], skip_special_tokens=True))
    return texts, float(n_stopped / max(len(lens), 1)), float(np.mean(lens)) if lens else 0.0


def generate_free_closed_loop(
    model,
    tok,
    prompt_ids: list[int],
    assist_start: int,
    layer: int,
    atlas: dict,
    *,
    mode: str,
    u_all: np.ndarray | None = None,
    const_dir_unit: np.ndarray | None = None,
    alpha: float = ALPHA_PRIMARY,
    tau: float = TAU_PRIMARY,
    max_new_tokens: int = MAX_NEW_TOKENS,
    device: str = "cuda",
    batch_size: int = DEFAULT_BATCH_SIZE,
    use_cache: bool = True,
) -> tuple[np.ndarray, list[str], dict]:
    """Closed-loop greedy autoregressive generation with assistant-only dyn_post_only (or same-history counterfactual norm-matched const_post_only)."""
    import torch

    if batch_size <= 0 or batch_size % 3 != 0:
        raise ValueError(f"batch_size must be a positive multiple of 3, got {batch_size}")
    if assist_start < 0 or assist_start >= len(prompt_ids):
        raise ValueError(f"assist_start={assist_start} must satisfy 0 <= assist_start < len(prompt_ids)={len(prompt_ids)}")

    eos_ids, pad_eos_id = get_eos_token_ids(model, tok)
    eos_tensor = torch.tensor(sorted(eos_ids), dtype=torch.long, device=device)

    h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)
    keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)
    rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)
    hc_t = torch.tensor(atlas["hc_all"], dtype=torch.float32, device=device)
    B_t = torch.tensor(atlas["B_scaled"], dtype=torch.float32, device=device)
    post_mask_t = torch.tensor(atlas["is_post_header"], dtype=torch.bool, device=device)  # (M_v,)

    def _compute_wg_post(h_active):
        q = h_active.float() - h_mean_t[None, None, :]
        q_u = q / torch.clamp(q.norm(dim=-1, keepdim=True), min=1e-12)
        logits = tau * torch.einsum("btd,md->btm", q_u, keys_t)
        logits = logits.masked_fill(~post_mask_t[None, None, :], -1e9)
        W = torch.softmax(logits, dim=-1)
        W = torch.where(post_mask_t[None, None, :], W, torch.zeros_like(W))
        W = W / torch.clamp(W.sum(dim=-1, keepdim=True), min=1e-12)
        r_bar = torch.einsum("btm,m->bt", W, rad_t)
        hc_hat = torch.einsum("btm,mkd->btkd", W, hc_t)
        r_hat = hc_hat.norm(dim=-1).mean(dim=-1)
        gamma_raw = r_bar / torch.clamp(r_hat, min=1e-8)
        gamma = torch.clamp(gamma_raw, max=GAMMA_MAX)
        return W, gamma, gamma_raw

    base_row = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    gamma_sum = 0.0
    gamma_count = 0
    gamma_max = 0.0
    total_capped = 0
    norm_sum = 0.0
    norm_count = 0
    max_norm_err = 0.0
    tile_mismatch = 0

    def _run_batch(v_m_batch, const_dir_batch=None) -> np.ndarray:
        nonlocal gamma_sum, gamma_count, gamma_max, total_capped, norm_sum, norm_count, max_norm_err

        seq_full = base_row.unsqueeze(0).expand(batch_size, -1).clone()
        gen_buf = torch.full((batch_size, max_new_tokens), pad_eos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        past_kv = None
        step_ctx = {"is_prefill": True, "active_mask": ~finished}

        const_nz = (const_dir_batch.norm(dim=-1) > 1e-6) if const_dir_batch is not None else None

        def _hook(_mod, _args, output):
            nonlocal gamma_sum, gamma_count, gamma_max, total_capped, norm_sum, norm_count, max_norm_err
            h = output[0] if isinstance(output, tuple) else output
            if v_m_batch is None:
                return output
            is_pre = step_ctx["is_prefill"] or (not use_cache)
            h_act = h[:, assist_start:, :] if is_pre else h
            W, gamma, gamma_raw = _compute_wg_post(h_act)
            WG = W * gamma.unsqueeze(-1)
            field_dyn = alpha * torch.einsum("btm,mbd->btd", WG, v_m_batch)
            if const_dir_batch is not None:
                tn = field_dyn.norm(dim=-1)  # (B, T_act)
                field = const_dir_batch[:, None, :] * tn[:, :, None]
                nz_act = const_nz & step_ctx["active_mask"]
                if bool(nz_act.any()):
                    err = float((field[nz_act].norm(dim=-1) - tn[nz_act]).abs().max().item())
                    if err > max_norm_err:
                        max_norm_err = err
            else:
                field = field_dyn

            am = step_ctx["active_mask"]
            if bool(am.any()):
                g_act = gamma[am]
                gr_act = gamma_raw[am]
                n_act = field[am].norm(dim=-1)
                gamma_sum += float(g_act.sum().item())
                gamma_count += int(g_act.numel())
                gx = float(g_act.max().item())
                if gx > gamma_max:
                    gamma_max = gx
                total_capped += int((gr_act > GAMMA_MAX).sum().item())
                norm_sum += float(n_act.sum().item())
                norm_count += int(n_act.numel())

            if is_pre:
                out = h.clone()
                out[:, assist_start:, :] = (h[:, assist_start:, :].float() + field.float()).to(h.dtype)
            else:
                out = (h.float() + field.float()).to(h.dtype)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        hook_handle = None
        if v_m_batch is not None:
            hook_handle = model.model.layers[layer - 1].register_forward_hook(_hook)

        try:
            for step_i in range(max_new_tokens):
                step_ctx["is_prefill"] = (step_i == 0)
                step_ctx["active_mask"] = ~finished
                if use_cache:
                    inp = seq_full if step_i == 0 else seq_full[:, -1:]
                    attn = torch.ones((batch_size, seq_full.shape[1]), dtype=torch.long, device=device)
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

                next_tok = model.lm_head(h_last[:, -1, :]).float().argmax(dim=-1)
                next_tok = torch.where(finished, torch.full_like(next_tok, pad_eos_id), next_tok)
                gen_buf[:, step_i] = next_tok
                seq_full = torch.cat([seq_full, next_tok.unsqueeze(1)], dim=1)
                is_eos = torch.isin(next_tok, eos_tensor)
                finished = finished | is_eos
                if bool(finished.all()):
                    break
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        return gen_buf.cpu().numpy().astype(np.int32)

    with torch.inference_mode():
        if mode == "unpatched":
            gen_all = _run_batch(None, None)
            tile_mismatch = int(np.sum(gen_all != gen_all[0:1]))
            if tile_mismatch != 0:
                raise RuntimeError(f"Unpatched free-gen batch copy mismatch: {tile_mismatch}")
            gen_ids = gen_all[0:1]
        elif mode == "oracle":
            reps = batch_size // 3
            site_idx = torch.tensor(np.tile(np.arange(3, dtype=np.int64), reps), dtype=torch.long, device=device)
            v_m = hc_t[:, site_idx, :]
            gen_all = _run_batch(v_m, None)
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
                v_m = torch.einsum("mbk,mkd->mbd", u_t[:, s0:s1, :], B_t)
                gen_ids[s0:s1] = _run_batch(v_m, None)
        elif mode == "const_matched":
            if u_all is None or const_dir_unit is None:
                raise ValueError("u_all and const_dir_unit required for const_matched free generation")
            n_q = int(u_all.shape[1])
            if n_q % batch_size != 0 or const_dir_unit.shape[0] != n_q:
                raise ValueError(f"Incompatible shapes for const_matched: n_q={n_q}, const={const_dir_unit.shape}")
            u_t = torch.tensor(u_all, dtype=torch.float32, device=device)
            dir_t = torch.tensor(const_dir_unit, dtype=torch.float32, device=device)
            gen_ids = np.empty((n_q, max_new_tokens), dtype=np.int32)
            for s0 in range(0, n_q, batch_size):
                s1 = s0 + batch_size
                v_m = torch.einsum("mbk,mkd->mbd", u_t[:, s0:s1, :], B_t)
                gen_ids[s0:s1] = _run_batch(v_m, dir_t[s0:s1])
            if max_norm_err > 1e-5:
                raise RuntimeError(f"Free-gen online norm matching exceeded 1e-5: {max_norm_err}")
        else:
            raise ValueError(f"Unknown free-gen mode: {mode}")

    texts_out, eos_stopped_frac, mean_gen_len = decode_before_eos(tok, gen_ids, eos_ids)
    stats = {
        "n_rows": int(gen_ids.shape[0]),
        "max_new_tokens": int(max_new_tokens),
        "use_cache": bool(use_cache),
        "mean_field_norm": float(norm_sum / max(norm_count, 1)),
        "mean_gamma": float(gamma_sum / max(gamma_count, 1)) if gamma_count > 0 else 1.0,
        "max_gamma": float(gamma_max) if gamma_count > 0 else 1.0,
        "total_gamma_capped": int(total_capped),
        "max_norm_err": float(max_norm_err),
        "tile_mismatch": int(tile_mismatch),
        "eos_stopped_frac": eos_stopped_frac,
        "mean_gen_len": mean_gen_len,
    }
    return gen_ids, texts_out, stats


def check_parity_for_free_gen(
    model,
    tok,
    prompt_ids: list[int],
    assist_start: int,
    layer: int,
    atlas: dict,
    device: str,
    *,
    use_cache: bool = True,
) -> dict:
    """Verify exact 0.0 zero-alpha closed-loop parity, pre-assistant invariance, header=0 mask, CPU-GPU match, & norm match."""
    import torch

    steps = 6
    b_test = 6  # 2 * 3 oracle copies
    eos_ids, pad_eos_id = get_eos_token_ids(model, tok)
    eos_tensor = torch.tensor(sorted(eos_ids), dtype=torch.long, device=device)

    with torch.inference_mode():
        # 1. Reference unmodified decoding (exact same use_cache path & EOS handling)
        seq_ref = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).expand(b_test, -1).clone()
        ref_buf = torch.full((b_test, steps), pad_eos_id, dtype=torch.long, device=device)
        finished = torch.zeros(b_test, dtype=torch.bool, device=device)
        past_kv = None
        h_ref_0 = None
        ref_logits_0 = None
        for step_i in range(steps):
            if use_cache:
                inp = seq_ref if step_i == 0 else seq_ref[:, -1:]
                attn = torch.ones((b_test, seq_ref.shape[1]), dtype=torch.long, device=device)
                out = model.model(input_ids=inp, attention_mask=attn, past_key_values=past_kv, use_cache=True, return_dict=True)
                past_kv = out.past_key_values
                h_ref = out.last_hidden_state
            else:
                h_ref = model.model(input_ids=seq_ref, attention_mask=torch.ones_like(seq_ref), use_cache=False, return_dict=True).last_hidden_state
            lg = model.lm_head(h_ref[:, -1, :]).float()
            if step_i == 0:
                h_ref_0 = h_ref
                ref_logits_0 = lg
            nxt = lg.argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, pad_eos_id), nxt)
            ref_buf[:, step_i] = nxt
            seq_ref = torch.cat([seq_ref, nxt.unsqueeze(1)], dim=1)
            finished = finished | torch.isin(nxt, eos_tensor)
            if bool(finished.all()):
                break
        ref_gen = ref_buf.cpu().numpy().astype(np.int32)

        # 2. Step-0 cached vs uncached logit parity (both are full prefill of prompt_ids)
        base_t = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).expand(b_test, -1)
        h_unc_0 = model.model(input_ids=base_t, attention_mask=torch.ones_like(base_t), use_cache=False, return_dict=True).last_hidden_state
        step0_cached_vs_uncached_logit_err = float((model.lm_head(h_unc_0[:, -1, :]).float() - ref_logits_0).abs().max().item())

        # Exact 0.0 zero-hook check directly on the active use_cache path
        def _zero_hk(_mod, _args, output):
            h = output[0] if isinstance(output, tuple) else output
            out = h.clone()
            out[:, assist_start:, :] = (h[:, assist_start:, :].float() + 0.0).to(h.dtype)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        hk_z = model.model.layers[layer - 1].register_forward_hook(_zero_hk)
        try:
            h_cached_zero_0 = model.model(
                input_ids=base_t, attention_mask=torch.ones_like(base_t), past_key_values=None, use_cache=use_cache, return_dict=True
            ).last_hidden_state
        finally:
            hk_z.remove()
        step0_zero_cached_h_err = float((h_cached_zero_0.float() - h_ref_0.float()).abs().max().item())
        step0_zero_cached_logit_err = float((model.lm_head(h_cached_zero_0[:, -1, :]).float() - ref_logits_0).abs().max().item())

        # 3. Zero-alpha closed-loop decoding (must match ref_gen token-for-token with 0 mismatches!)
        gen_zero, _, st_zero = generate_free_closed_loop(
            model, tok, prompt_ids, assist_start, layer, atlas,
            mode="oracle", alpha=0.0, tau=TAU_PRIMARY, max_new_tokens=steps, device=device, batch_size=b_test, use_cache=use_cache,
        )

        # 4. Step-0 exact 0.0 zero-hook hidden & logit check + CPU vs GPU post_only routing/gamma check
        h_pre, kw_pre = capture_pre_cut_state(model, base_t, torch.ones_like(base_t), layer)
        h_zero = forward_tail_from_layer(model, h_pre, kw_pre, layer, assist_start, None)
        step0_zero_h_err = float((h_zero.float() - h_unc_0.float()).abs().max().item())
        step0_zero_logit_err = float((model.lm_head(h_zero[:, -1, :]).float() - model.lm_head(h_unc_0[:, -1, :]).float()).abs().max().item())

        h_neu_np = h_pre[0, assist_start:, :].float().cpu().numpy()
        w_cpu, g_cpu, _, _ = compute_routing_and_gamma(h_neu_np, atlas, tau=TAU_PRIMARY, post_only=True)
        h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)
        keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)
        rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)
        hc_t = torch.tensor(atlas["hc_all"], dtype=torch.float32, device=device)
        pmask_t = torch.tensor(atlas["is_post_header"], dtype=torch.bool, device=device)

        q = h_pre[0:1, assist_start:, :].float() - h_mean_t[None, None, :]
        q_u = q / torch.clamp(q.norm(dim=-1, keepdim=True), min=1e-12)
        logits_g = (TAU_PRIMARY * torch.einsum("btd,md->btm", q_u, keys_t)).masked_fill(~pmask_t[None, None, :], -1e9)
        w_gpu = torch.softmax(logits_g, dim=-1)
        w_gpu = torch.where(pmask_t[None, None, :], w_gpu, torch.zeros_like(w_gpu))
        w_gpu = w_gpu / torch.clamp(w_gpu.sum(dim=-1, keepdim=True), min=1e-12)
        r_bar = torch.einsum("btm,m->bt", w_gpu, rad_t)
        r_hat = torch.einsum("btm,mkd->btkd", w_gpu, hc_t).norm(dim=-1).mean(dim=-1)
        g_gpu = torch.clamp(r_bar / torch.clamp(r_hat, min=1e-8), max=GAMMA_MAX)

        w_diff = float(np.max(np.abs(w_gpu[0].cpu().numpy() - w_cpu)))
        g_diff = float(np.max(np.abs(g_gpu[0].cpu().numpy() - g_cpu)))
        header_weight_max = float(w_gpu[0, :, ~pmask_t].abs().max().item()) if bool((~pmask_t).any()) else 0.0

        # 5. Active step-0 pre-assistant invariance (exact 0.0) & positive logit shift
        site_idx = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long, device=device)
        v_m = hc_t[:, site_idx, :]
        WG = (w_gpu * g_gpu.unsqueeze(-1)).expand(b_test, -1, -1)
        field_act = ALPHA_PRIMARY * torch.einsum("btm,mbd->btd", WG, v_m)
        h_act = forward_tail_from_layer(model, h_pre, kw_pre, layer, assist_start, {layer: ("add_field", field_act)})
        active_logit_shift = float((model.lm_head(h_act[:, -1, :]).float() - model.lm_head(h_unc_0[:, -1, :]).float()).abs().max().item())
        pre_assist_err = float((h_act[:, :assist_start] - h_zero[:, :assist_start]).abs().max().item())

        # 6. Active oracle cached vs uncached 6-step parity + online const_post_only norm-match parity
        gen_act_cached, _, st_act = generate_free_closed_loop(
            model, tok, prompt_ids, assist_start, layer, atlas,
            mode="oracle", alpha=ALPHA_PRIMARY, tau=TAU_PRIMARY, max_new_tokens=steps, device=device, batch_size=b_test, use_cache=True,
        )
        gen_act_uncached, _, _ = generate_free_closed_loop(
            model, tok, prompt_ids, assist_start, layer, atlas,
            mode="oracle", alpha=ALPHA_PRIMARY, tau=TAU_PRIMARY, max_new_tokens=steps, device=device, batch_size=b_test, use_cache=False,
        )
        active_cached_vs_uncached_mismatches = int(np.sum(gen_act_cached != gen_act_uncached))

        # Test online const_matched with tiled 3-site unit vectors (exact norm match <= 1e-5)
        u_test = np.zeros((atlas["n_valid"], b_test, 2), dtype=np.float32)
        for m_i in range(atlas["n_valid"]):
            ym = unit_or_zero(atlas["y_all"][m_i]).astype(np.float32)
            u_test[m_i] = np.tile(ym, (b_test // 3, 1))
        c_dir = unit_or_zero(atlas["post_mean_plane"]["oracle_exact"]).astype(np.float32)
        c_dir_tiled = np.tile(c_dir, (b_test // 3, 1))
        gen_const, _, st_const = generate_free_closed_loop(
            model, tok, prompt_ids, assist_start, layer, atlas,
            mode="const_matched", u_all=u_test, const_dir_unit=c_dir_tiled,
            alpha=ALPHA_PRIMARY, tau=TAU_PRIMARY, max_new_tokens=steps, device=device, batch_size=b_test, use_cache=use_cache,
        )
        const_reshaped = gen_const.reshape(b_test // 3, 3, steps)
        const_tile_mismatch = int(np.sum(const_reshaped != const_reshaped[0:1]))

    ref_batch_mismatch = int(np.sum(ref_gen != ref_gen[0:1]))
    token_mismatches = int(np.sum(gen_zero != ref_gen[:3]))
    out = {
        "ref_batch_mismatch": ref_batch_mismatch,
        "zero_alpha_token_mismatches": token_mismatches,
        "step0_zero_h_err": step0_zero_h_err,
        "step0_zero_logit_err": step0_zero_logit_err,
        "step0_zero_cached_h_err": step0_zero_cached_h_err,
        "step0_zero_cached_logit_err": step0_zero_cached_logit_err,
        "step0_cached_vs_uncached_logit_err": step0_cached_vs_uncached_logit_err,
        "pre_assist_err": pre_assist_err,
        "header_weight_max": header_weight_max,
        "zero_tile_mismatch": st_zero["tile_mismatch"],
        "active_tile_mismatch": st_act["tile_mismatch"],
        "const_tile_mismatch": const_tile_mismatch,
        "const_online_max_norm_err": st_const["max_norm_err"],
        "cpu_vs_gpu_w_max_diff": w_diff,
        "cpu_vs_gpu_gamma_max_diff": g_diff,
        "active_logit_shift": active_logit_shift,
        "active_cached_vs_uncached_token_mismatches": active_cached_vs_uncached_mismatches,
    }
    step0_cu_tol = 1e-5 if device == "cpu" else 0.25
    if (
        ref_batch_mismatch != 0
        or token_mismatches != 0
        or step0_zero_h_err != 0.0
        or step0_zero_logit_err != 0.0
        or step0_zero_cached_h_err != 0.0
        or step0_zero_cached_logit_err != 0.0
        or step0_cached_vs_uncached_logit_err > step0_cu_tol
        or pre_assist_err != 0.0
        or header_weight_max != 0.0
        or st_zero["tile_mismatch"] != 0
        or st_act["tile_mismatch"] != 0
        or const_tile_mismatch != 0
        or st_const["max_norm_err"] > 1e-5
        or w_diff > 1e-5
        or g_diff > 1e-5
        or active_logit_shift <= 0.0
        or (device == "cpu" and active_cached_vs_uncached_mismatches != 0)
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
            ["git", "-C", str(root), "status", "--porcelain", "experiments/molecular_2d_free_gen"],
            text=True,
        ).strip()
    )
    return commit, (code_dirty or exp_dirty)


def save_outputs(out_dir: Path, npz_data: dict[str, np.ndarray], free_gen_data: dict, meta: dict) -> None:
    tmp_npz = out_dir / "part_m2d_l19a.tmp.npz"
    final_npz = out_dir / "part_m2d_l19a.npz"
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
    use_cache: bool = True,
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    exec_commit, exec_dirty = resolve_execution_commit(execution_commit)
    if exec_dirty and not allow_dirty:
        raise RuntimeError("Refusing to run M2D-L19A from dirty git checkout. Commit first or pass --allow-dirty.")

    manifest = json.loads((bundle_dir / "manifest.json").read_bytes())
    for name, expected in manifest.items():
        if digest(bundle_dir / name) != expected:
            raise ValueError(f"Bundle integrity failure on {name}")
    lock = json.loads((bundle_dir / "lock_l19a.json").read_bytes())
    texts_l19a = json.loads((bundle_dir / "texts_l19a.json").read_bytes())
    mol = dict(np.load(bundle_dir / "molecular_l19a.npz"))
    pv = build_l19a_mol_views(mol)

    n_q = 2 * len(pv["test_group"])
    n_fg = 2 * len(pv["fg_pair_idx"])
    if n_q % batch_size != 0 or n_fg % batch_size != 0 or batch_size % 3 != 0:
        raise ValueError(f"batch_size={batch_size} incompatible with L16_FRESH (n_q={n_q}, n_fg={n_fg})")

    npz_data: dict[str, np.ndarray] = {}
    free_gen_data: dict = {"experiment": "M2D-L19A", "models": {}}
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
        "experiment": "M2D-L19A",
        "tier": lock["tier"],
        "seed": SEED,
        "lam_diff": LAM_DIFF,
        "tau_primary": TAU_PRIMARY,
        "alpha_primary": ALPHA_PRIMARY,
        "alpha_diag": ALPHA_DIAG,
        "gamma_max": GAMMA_MAX,
        "max_new_tokens": max_new_tokens,
        "use_cache": use_cache,
        "batch_size": batch_size,
        "device": device,
        "precision": "bfloat16" if device == "cuda" else "float32_or_mock",
        "bundle_lock": lock,
        "execution_commit": exec_commit,
        "execution_dirty": exec_dirty,
        "run_gpu_sha256": digest(Path(__file__).resolve()),
        "models": {},
    }

    for mkey in ("qwen", "olmo2"):
        mspec = lock["models"][mkey]
        p_cut = int(mspec["primary_cut"])
        s_cut = int(mspec["secondary_cut"])
        t_mod = time.time()
        print(f"\n==================== M2D-L19A MODEL: {mkey} (primary=cut{p_cut}, secondary=cut{s_cut}) ====================", flush=True)

        local_snapshot: Path | None = None
        if model_tok_map is None:
            import torch
            torch.manual_seed(SEED)
            torch.set_grad_enabled(False)
            model, tok, local_snapshot = load_checkpoint(mspec, device)
        else:
            model, tok = model_tok_map[mkey]

        tok_info = verify_and_build_chat_specs(tok, texts_l19a)
        atlas_pri = build_chat_frame_atlas(model, tok, texts_l19a, tok_info, p_cut, device)
        atlas_sec = build_chat_frame_atlas(model, tok, texts_l19a, tok_info, s_cut, device)

        # Preflight exact 0.0 parity on primary & secondary layers + closed-loop free generation on both prompts
        parity = {
            f"cut{p_cut}": check_parity_for_layer(model, tok, tok_info["p_neu"], p_cut, device),
            f"cut{s_cut}": check_parity_for_layer(model, tok, tok_info["p_neu"], s_cut, device),
        }
        for fg_name, fg_spec in tok_info["fg_prompts"].items():
            parity[f"free_gen__{fg_name}__cut{p_cut}"] = check_parity_for_free_gen(
                model, tok, fg_spec["prompt_ids"], fg_spec["assist_start"], p_cut, atlas_pri, device, use_cache=use_cache
            )
        print(f"[{mkey}] All layer + closed-loop free-gen preflight parity checks PASS!", flush=True)

        mod_meta: dict = {
            "repo": mspec["repo"],
            "revision": mspec["revision"],
            "primary_cut": p_cut,
            "secondary_cut": s_cut,
            "parity": parity,
            "token_info": {
                "pb_len": tok_info["pb_len"],
                "fb_lens": tok_info["fb_lens"],
                "header_end_tok": tok_info["header_end_tok"],
                "set_order": texts_l19a["forced_choice"]["set_order"],
                "set_slices": tok_info["set_slices"],
                "fg_prompts": {
                    k: {"assist_start": v["assist_start"], "lead_len": v["lead_len"], "total_len": len(v["prompt_ids"])}
                    for k, v in tok_info["fg_prompts"].items()
                },
            },
            "atlas_stats": {},
            "gamma_diagnostics": {},
            "oracles": {"primary": [], "secondary": []},
            "arms": {"primary": []},
            "field_norm_diagnostics": {"primary": {}},
            "norm_match_diagnostics": {"primary": {}},
            "free_gen_stats": {"primary": {}, "secondary": {}},
        }
        meta["models"][mkey] = mod_meta
        free_gen_data["models"][mkey] = {"primary": {}, "secondary": {}}

        import torch

        def _precompute_fc_cache_and_weights(cut_tag: str, layer: int, atlas_p: dict):
            specs_post = tok_info["specs_post"]
            pre_cache: dict = {}
            w_post_l, g_post_l, ek_post_l, gs_post_l = [], [], [], []
            with torch.inference_mode():
                for sp in specs_post:
                    full_ids = sp["full_ids"]
                    ppos = int(sp["patch_pos"])
                    base_ids = torch.tensor(full_ids, dtype=torch.long, device=device)
                    inp_b = base_ids.unsqueeze(0).expand(batch_size, -1)
                    attn_b = torch.ones_like(inp_b)
                    h_pre, kw_pre = capture_pre_cut_state(model, inp_b, attn_b, layer)
                    pre_cache[(layer, tuple(full_ids), batch_size)] = (h_pre, kw_pre)
                    h_np = h_pre[0, ppos:, :].float().cpu().numpy()
                    wp, gp, ekp, gsp = compute_routing_and_gamma(h_np, atlas_p, tau=TAU_PRIMARY, post_only=True)
                    w_post_l.append(wp)
                    g_post_l.append(gp)
                    ek_post_l.append(ekp)
                    gs_post_l.append(gsp)

            mod_meta["atlas_stats"][cut_tag] = {
                "layer": layer,
                "n_raw": atlas_p["n_raw"],
                "n_valid": atlas_p["n_valid"],
                "n_post_valid": atlas_p["n_post_valid"],
                "header_valid": atlas_p["header_valid"],
                "header_rad": atlas_p["header_rad"],
                "mean_post_rad": float(atlas_p["rad_all"][atlas_p["is_post_header"]].mean()),
                "post_mean_rad": float(atlas_p["post_mean_plane"]["rad"]),
                "mean_eff_k_post_only": float(np.mean(ek_post_l)),
            }
            mod_meta["gamma_diagnostics"][cut_tag] = {
                "min": float(min(x["min"] for x in gs_post_l)),
                "mean": float(np.mean([x["mean"] for x in gs_post_l])),
                "max": float(max(x["max"] for x in gs_post_l)),
                "max_raw": float(max(x["max_raw"] for x in gs_post_l)),
                "total_capped": int(sum(x["n_capped"] for x in gs_post_l)),
            }
            return specs_post, pre_cache, w_post_l, g_post_l

        # ---- PART 1: Primary Forced-Choice Transfer Sanity Check (L16_FRESH a1..b4) ----
        print(f"[{mkey}] Part 1: Chat-formatted forced-choice transfer (cut{p_cut})...", flush=True)
        specs_post, pre_cache, w_post_l, g_post_l = _precompute_fc_cache_and_weights("primary", p_cut, atlas_pri)

        # 1a. Unpatched baseline
        tm, ts, fm, fs, sp_u, _ = score_specs_single_or_field(model, specs_post, None, None, None, device, batch_size)
        _store_scores(f"{mkey}__fc__unpatched", tm, ts, fm, fs, sp_u)

        # 1b. Batch-60 exact text-only oracles (dyn_post_only a0.75, a1.0, const_post_only a0.75)
        pm_pri = atlas_pri["post_mean_plane"]
        fc_oracles = [
            (
                "dyn_post_only_a0.75",
                "add_field",
                [
                    (ALPHA_PRIMARY * g_post_l[ci][None, :, None] * np.einsum("tm,mkd->ktd", w_post_l[ci].astype(np.float64), atlas_pri["hc_all"])).astype(np.float32)
                    for ci in range(len(specs_post))
                ],
            ),
            (
                "dyn_post_only_a1.0",
                "add_field",
                [
                    (ALPHA_DIAG * g_post_l[ci][None, :, None] * np.einsum("tm,mkd->ktd", w_post_l[ci].astype(np.float64), atlas_pri["hc_all"])).astype(np.float32)
                    for ci in range(len(specs_post))
                ],
            ),
            ("const_post_only_a0.75", "add_stream", (ALPHA_PRIMARY * pm_pri["oracle_exact"]).astype(np.float32)),
        ]
        for oname, op_m, vec_o in fc_oracles:
            tm, ts, fm, fs, sp_o, _ = score_specs_single_or_field(
                model, specs_post, p_cut, op_m, vec_o, device, batch_size, pre_cache
            )
            _store_scores(f"{mkey}__fc__oracle__{oname}", tm, ts, fm, fs, sp_o)
            mod_meta["oracles"]["primary"].append(oname)

        # 1c. Molecular arms (10 arms: dyn_post_only live/swap/static/shuf_0..3/desc + exact norm-matched const_post_only live/swap)
        n_cal = len(pv["cal_group"])
        sh_flips = make_sign_flips(f"{mkey}_l19a_shuf", N_SHUFFLE, n_pairs=n_cal)
        u_cache_pri: dict[tuple, np.ndarray] = {}

        def _get_u(atlas_p: dict, cache: dict, mtag: str, swap: bool, sf_tag: str, sf_vec: np.ndarray | None) -> np.ndarray:
            ck = (mtag, swap, sf_tag)
            if ck not in cache:
                cache[ck] = np.stack(
                    [make_u_2d(pv, mtag, atlas_p["y_all"][m], sign_flips=sf_vec, swap=swap) for m in range(atlas_p["n_valid"])],
                    axis=0,
                )
            return cache[ck]

        arm_names: list[str] = []
        buf = {k: [] for k in ("tail_mean", "tail_sum", "full_mean", "full_sum")}

        def _rec(aname: str, tm, ts, fm, fs, mean_nrm: float, ta: float):
            arm_names.append(aname)
            buf["tail_mean"].append(tm)
            buf["tail_sum"].append(ts)
            buf["full_mean"].append(fm)
            buf["full_sum"].append(fs)
            mod_meta["field_norm_diagnostics"]["primary"][aname] = mean_nrm
            print(f"  [{mkey} FC cut{p_cut}] {aname:36s} norm={mean_nrm:.3f} ({time.time()-ta:5.1f}s)", flush=True)

        dyn_post_norms: dict[bool, list[np.ndarray]] = {}
        for swap in (False, True):
            ta = time.time()
            aname = "dyn_post_only__topo_live_swap" if swap else "dyn_post_only__topo_live"
            u_all = _get_u(atlas_pri, u_cache_pri, "topo_live", swap, "none", None)
            tm, ts, fm, fs, nrm, nrms_list = score_norm_frame_field_molecules(
                model, specs_post, p_cut, w_post_l, g_post_l, u_all, atlas_pri["B_scaled"], ALPHA_PRIMARY,
                device, batch_size, pre_cache, return_norms=True,
            )
            dyn_post_norms[swap] = nrms_list
            _rec(aname, tm, ts, fm, fs, nrm, ta)

        const_dirs_pri: dict[bool, np.ndarray] = {}
        for swap in (False, True):
            ta = time.time()
            v_pm_raw = make_delta_vec(pv, "topo_live", pm_pri["y_f3"], pm_pri["basis_f3"], pm_pri["rad"], alpha=1.0, swap=swap)
            u_pm_dir = unit_or_zero(v_pm_raw).astype(np.float32)
            const_dirs_pri[swap] = u_pm_dir
            tm, ts, fm, fs, nrm, err = score_norm_matched_const_molecules(
                model, specs_post, p_cut, u_pm_dir, dyn_post_norms[swap], device, batch_size, pre_cache
            )
            aname = "const_post_only__topo_live_swap" if swap else "const_post_only__topo_live"
            mod_meta["norm_match_diagnostics"]["primary"][aname] = err
            _rec(aname, tm, ts, fm, fs, nrm, ta)

        remaining_fc = [
            ("dyn_post_only__topo_static_e2e", "topo_static_e2e", False, "none", None),
            *[(f"dyn_post_only__topo_live_shuf_{i}", "topo_live", False, f"shuf_{i}", sf) for i, sf in enumerate(sh_flips)],
            ("dyn_post_only__desc_15d", "desc_15d", False, "none", None),
        ]
        for aname, mtag, sw, sft, sfv in remaining_fc:
            ta = time.time()
            u_all = _get_u(atlas_pri, u_cache_pri, mtag, sw, sft, sfv)
            tm, ts, fm, fs, nrm = score_norm_frame_field_molecules(
                model, specs_post, p_cut, w_post_l, g_post_l, u_all, atlas_pri["B_scaled"], ALPHA_PRIMARY,
                device, batch_size, pre_cache,
            )
            _rec(aname, tm, ts, fm, fs, nrm, ta)

        for k_suf, k_buf in (("tail_mean_lp", "tail_mean"), ("tail_sum_lp", "tail_sum"), ("full_mean_lp", "full_mean"), ("full_sum_lp", "full_sum")):
            npz_data[f"{mkey}__fc__{k_suf}"] = np.stack(buf[k_buf], axis=0)
        mod_meta["arms"]["primary"] = arm_names
        pre_cache.clear()
        if device == "cuda":
            torch.cuda.empty_cache()

        # Prepare subsetted free-gen molecular u_all & const_dir arrays (180 stratified pairs = 360 mols)
        fg_idx = pv["fg_pair_idx"]
        fg_u_pri = {
            "dyn_post_only": subset_pair_rows(_get_u(atlas_pri, u_cache_pri, "topo_live", False, "none", None), fg_idx),
            "dyn_post_only_static": subset_pair_rows(_get_u(atlas_pri, u_cache_pri, "topo_static_e2e", False, "none", None), fg_idx),
            "label_swap": subset_pair_rows(_get_u(atlas_pri, u_cache_pri, "topo_live", True, "none", None), fg_idx),
            "desc_15d": subset_pair_rows(_get_u(atlas_pri, u_cache_pri, "desc_15d", False, "none", None), fg_idx),
            **{
                f"shuf_{i}": subset_pair_rows(_get_u(atlas_pri, u_cache_pri, "topo_live", False, f"shuf_{i}", sf), fg_idx)
                for i, sf in enumerate(sh_flips)
            },
        }
        fg_const_dir_pri = subset_pair_rows(const_dirs_pri[False], fg_idx)
        u_cache_pri.clear()
        meta["max_tile_copy_spread"] = max_spread_global
        save_outputs(out_dir, npz_data, free_gen_data, meta)

        # ---- PART 2: Primary Closed-Loop Free Generation (cut_primary, both prompts, full causal stack) ----
        print(f"[{mkey}] Part 2: Primary closed-loop free generation (cut{p_cut}, max_new_tokens={max_new_tokens})...", flush=True)
        fg_arm_schedule = [
            ("unpatched", "unpatched", None, None, 0.0),
            ("oracle_3", "oracle", None, None, ALPHA_PRIMARY),
            ("oracle_3_a1.0", "oracle", None, None, ALPHA_DIAG),
            ("dyn_post_only", "molecules", fg_u_pri["dyn_post_only"], None, ALPHA_PRIMARY),
            ("dyn_post_only_static", "molecules", fg_u_pri["dyn_post_only_static"], None, ALPHA_PRIMARY),
            ("const_post_only", "const_matched", fg_u_pri["dyn_post_only"], fg_const_dir_pri, ALPHA_PRIMARY),
            ("label_swap", "molecules", fg_u_pri["label_swap"], None, ALPHA_PRIMARY),
            ("shuf_0", "molecules", fg_u_pri["shuf_0"], None, ALPHA_PRIMARY),
            ("shuf_1", "molecules", fg_u_pri["shuf_1"], None, ALPHA_PRIMARY),
            ("shuf_2", "molecules", fg_u_pri["shuf_2"], None, ALPHA_PRIMARY),
            ("shuf_3", "molecules", fg_u_pri["shuf_3"], None, ALPHA_PRIMARY),
            ("desc_15d", "molecules", fg_u_pri["desc_15d"], None, ALPHA_PRIMARY),
            ("dyn_post_only_a1.0", "molecules", fg_u_pri["dyn_post_only"], None, ALPHA_DIAG),
        ]

        for fg_name, fg_spec in tok_info["fg_prompts"].items():
            free_gen_data["models"][mkey]["primary"][fg_name] = {
                "layer": p_cut,
                "user": fg_spec["user"],
                "lead_in": fg_spec["lead_in"],
                "assist_start": fg_spec["assist_start"],
                "wording_blind": fg_spec["wording_blind"],
                "arms": {},
            }
            mod_meta["free_gen_stats"]["primary"][fg_name] = {}

            for aname, mode, u_arr, c_dir, af in fg_arm_schedule:
                ta = time.time()
                g_ids, g_txts, g_st = generate_free_closed_loop(
                    model, tok, fg_spec["prompt_ids"], fg_spec["assist_start"], p_cut, atlas_pri,
                    mode=mode, u_all=u_arr, const_dir_unit=c_dir, alpha=af, tau=TAU_PRIMARY,
                    max_new_tokens=max_new_tokens, device=device, batch_size=batch_size, use_cache=use_cache,
                )
                npz_data[f"{mkey}__fg_pri__{fg_name}__{aname}"] = g_ids
                free_gen_data["models"][mkey]["primary"][fg_name]["arms"][aname] = g_txts
                mod_meta["free_gen_stats"]["primary"][fg_name][aname] = g_st
                print(
                    f"  [{mkey} FG cut{p_cut} {fg_name}] {aname:22s} norm={g_st['mean_field_norm']:.3f} "
                    f"gamma={g_st['mean_gamma']:.2f} nerr={g_st['max_norm_err']:.1e} len={g_st['mean_gen_len']:.1f} "
                    f"({time.time()-ta:5.1f}s) sample={g_txts[0][:70]!r}",
                    flush=True,
                )
                if mode == "oracle":
                    for si, sname in enumerate(SITE_NAMES):
                        print(f"    [ORACLE {aname} {sname:5s}] -> {g_txts[si]!r}", flush=True)

            save_outputs(out_dir, npz_data, free_gen_data, meta)

        # ---- PART 3: Secondary Depth Diagnostic (cut_secondary, non-gating) ----
        print(f"[{mkey}] Part 3: Secondary depth diagnostic (cut{s_cut}, non-gating)...", flush=True)
        specs_sec, pre_cache_sec, w_sec_l, g_sec_l = _precompute_fc_cache_and_weights("secondary", s_cut, atlas_sec)
        vec_o_sec = [
            (ALPHA_PRIMARY * g_sec_l[ci][None, :, None] * np.einsum("tm,mkd->ktd", w_sec_l[ci].astype(np.float64), atlas_sec["hc_all"])).astype(np.float32)
            for ci in range(len(specs_sec))
        ]
        tm, ts, fm, fs, sp_o, _ = score_specs_single_or_field(
            model, specs_sec, s_cut, "add_field", vec_o_sec, device, batch_size, pre_cache_sec
        )
        _store_scores(f"{mkey}__fc_sec__oracle__dyn_post_only_a0.75", tm, ts, fm, fs, sp_o)
        mod_meta["oracles"]["secondary"].append("dyn_post_only_a0.75")
        pre_cache_sec.clear()
        if device == "cuda":
            torch.cuda.empty_cache()

        u_cache_sec: dict[tuple, np.ndarray] = {}
        fg_u_sec = {
            "dyn_post_only": subset_pair_rows(_get_u(atlas_sec, u_cache_sec, "topo_live", False, "none", None), fg_idx),
            "label_swap": subset_pair_rows(_get_u(atlas_sec, u_cache_sec, "topo_live", True, "none", None), fg_idx),
        }
        u_cache_sec.clear()
        sec_fg_schedule = [
            ("oracle_3", "oracle", None, ALPHA_PRIMARY),
            ("dyn_post_only", "molecules", fg_u_sec["dyn_post_only"], ALPHA_PRIMARY),
            ("label_swap", "molecules", fg_u_sec["label_swap"], ALPHA_PRIMARY),
        ]
        for fg_name, fg_spec in tok_info["fg_prompts"].items():
            free_gen_data["models"][mkey]["secondary"][fg_name] = {
                "layer": s_cut,
                "user": fg_spec["user"],
                "lead_in": fg_spec["lead_in"],
                "assist_start": fg_spec["assist_start"],
                "wording_blind": fg_spec["wording_blind"],
                "arms": {},
            }
            mod_meta["free_gen_stats"]["secondary"][fg_name] = {}
            for aname, mode, u_arr, af in sec_fg_schedule:
                ta = time.time()
                g_ids, g_txts, g_st = generate_free_closed_loop(
                    model, tok, fg_spec["prompt_ids"], fg_spec["assist_start"], s_cut, atlas_sec,
                    mode=mode, u_all=u_arr, const_dir_unit=None, alpha=af, tau=TAU_PRIMARY,
                    max_new_tokens=max_new_tokens, device=device, batch_size=batch_size, use_cache=use_cache,
                )
                npz_data[f"{mkey}__fg_sec__{fg_name}__{aname}"] = g_ids
                free_gen_data["models"][mkey]["secondary"][fg_name]["arms"][aname] = g_txts
                mod_meta["free_gen_stats"]["secondary"][fg_name][aname] = g_st
                print(
                    f"  [{mkey} FG cut{s_cut} {fg_name}] {aname:22s} norm={g_st['mean_field_norm']:.3f} "
                    f"({time.time()-ta:5.1f}s) sample={g_txts[0][:70]!r}",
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
    print(f"\n[M2D-L19A] DONE in {meta['elapsed_s']}s | max_tile_copy_spread={max_spread_global:.3e}", flush=True)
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
    ap.add_argument("--no-kv-cache", action="store_true")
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
        use_cache=not args.no_kv_cache,
    )


if __name__ == "__main__":
    main()

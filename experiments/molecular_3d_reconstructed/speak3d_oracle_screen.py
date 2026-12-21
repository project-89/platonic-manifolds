"""Self-contained Commit-1a molecule-blind Instruct oracle screen for M3D-25 (speak3d01).

Evaluates ONLY calibration text states (s = -1.0, 0.0, +1.0 — ZERO molecules!) across:
  1. Qwen/Qwen2.5-7B-Instruct (revision a09a35458c..., cut21)
  2. allenai/OLMo-2-1124-7B-Instruct (revision 470b1fba1a..., cut24)

Runs:
  - Hard 0.0 layer parity + KV-cached closed-loop free-gen preflight parity
  - Complete candidate screening for:
      * ring_open_0..3, ring_direct_0..2, ring_fc (rg1..8 x 2)
      * chiral_open_0..3, chiral_direct_0..2, chiral_fc (ch1..6 x 2)
      * chiral_rev (ch_rv1..6 x 2 under matched away vs toward, identical away atlas, zero rule hints)
    across ALPHA_GRID = [0.75, 1.0, 1.25]
  - Deterministic Commit-1a selection algorithm outputting `oracle_screen_receipt.json`
    with EVERY candidate's verbatim outputs, token IDs, token-0 top-2 margins, parser
    verdicts, FC margins, and selection decisions.

Usage (on Colab G4/L4 or local GPU):
  python -B speak3d_oracle_screen.py --out /content/oracle_screen_receipt.json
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
    from .speak3d_parser import parse_domain_output
    from .speak3d_prompts import build_screen_inventory, verify_prompt_inventory
except ImportError:
    from speak3d_parser import parse_domain_output
    from speak3d_prompts import build_screen_inventory, verify_prompt_inventory

BATCH_SIZE = 60
ALPHA_GRID = (0.75, 1.0, 1.25)
TAU_PRIMARY = 10.0
GAMMA_MAX = 4.0
RADIUS_FLOOR = 1e-4
MAX_NEW_TOKENS = 28
MAX_TILE_SPREAD_TOL = 1e-6
FC_MARGIN_FLOOR = 0.05

INSTRUCT_MODELS = {
    "qwen": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "layers": 28,
        "hidden": 3584,
        "primary_cut": 21,
        "files": {
            "config.json": "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c",
            "generation_config.json": "3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f",
            "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
            "model-00001-of-00004.safetensors": "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
            "model-00002-of-00004.safetensors": "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
            "model-00003-of-00004.safetensors": "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
            "model-00004-of-00004.safetensors": "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd",
            "model.safetensors.index.json": "624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028",
            "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
            "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
        },
    },
    "olmo2": {
        "repo": "allenai/OLMo-2-1124-7B-Instruct",
        "revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
        "layers": 32,
        "hidden": 4096,
        "primary_cut": 24,
        "files": {
            "config.json": "ff8cc8709a229515676797ab6f343a09391041c9a8fbbc78bfec5be4c2e3664e",
            "generation_config.json": "73e7f06e4ea172c6edeb1a44cab4a603e76962a85ea7ef3245769ba46ca23a30",
            "merges.txt": "b6fe424e334903f7fb84d3a106d9730455f4744b9fe3c21ee136d97a00e72502",
            "model-00001-of-00003.safetensors": "05ae91e1171f1f1753b23df3a5a6740d89da377932b33a1661bb7485d6ec530e",
            "model-00002-of-00003.safetensors": "0d41b81fe0d7e4c1d673a77beded5ee77080e39d6a6940b523e82f61eaa1dcbd",
            "model-00003-of-00003.safetensors": "51d701cc400703094ae4b6434b067ee8810056170ce4703e93b2f5b2cb93a51d",
            "model.safetensors.index.json": "e3ade1329e38dc608cf6588a7a5d52df2d4d0eb0042d8cdc690a5e349c0963fd",
            "special_tokens_map.json": "78afb564e81264029b25f9caf24bda2521d5bdaeff5cd3fdbc01d3da2e8ce2f2",
            "tokenizer.json": "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca",
            "tokenizer_config.json": "50c412c57d832057a3d5db42064c741f751e570f7c8788f037bfb0d2dd6e5f49",
            "vocab.json": "9e14712c91b37c7aab74b1306baa46ac342d620637a4b44523cdc3aec7d24195",
        },
    },
}


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unit_or_zero(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    nrm = np.linalg.norm(x64, axis=-1, keepdims=True)
    return np.where(nrm > 1e-12, x64 / np.maximum(nrm, 1e-12), 0.0)


def load_instruct_model(spec: dict, device: str):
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
    for fname, expected in spec["files"].items():
        got = file_sha256(local / fname)
        if got != expected:
            raise ValueError(f"SHA-256 mismatch on {spec['repo']}/{fname}: {got} != {expected}")
    shards = {p.name for p in local.glob("*.safetensors")}
    expected_shards = {f for f in spec["files"] if f.endswith(".safetensors")}
    if shards != expected_shards:
        raise ValueError(f"Unexpected safetensors set: {shards} vs {expected_shards}")

    kwargs = {"local_files_only": True, "use_safetensors": True, "attn_implementation": "sdpa"}
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
    tf_major = int(version("transformers").split(".")[0])
    kwargs["dtype" if tf_major >= 5 else "torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(str(local), **kwargs).eval()
    if device != "cuda":
        model.to(device)
    if len(model.model.layers) != spec["layers"] or model.config.hidden_size != spec["hidden"]:
        raise ValueError(f"Geometry mismatch on {spec['repo']}")
    tok = AutoTokenizer.from_pretrained(str(local), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return model, tok


def get_eos_token_ids(model, tok) -> Tuple[set, int]:
    eos_set = set()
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
        raise ValueError("Missing eos_token_id")
    pad_eos = int(tok.eos_token_id) if tok.eos_token_id is not None else min(eos_set)
    return eos_set, pad_eos


def render_chat_prefix(tok, system_prompt: str, user_msg: str) -> Tuple[str, List[int]]:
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


def encode_continuation_checked(tok, chat_prefix: str, prefix_ids: Sequence[int], cont: str, label: str) -> List[int]:
    c_ids = tok.encode(cont, add_special_tokens=False)
    if not c_ids:
        raise ValueError(f"Empty continuation encoding for {label}: {cont!r}")
    full_ids = tok.encode(chat_prefix + cont, add_special_tokens=False)
    if full_ids != list(prefix_ids) + c_ids:
        raise ValueError(f"BPE drift on {label}: {cont!r}")
    return c_ids


def first_diff_idx(a: Sequence[int], b: Sequence[int]) -> int:
    m = min(len(a), len(b))
    for i in range(m):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return m
    raise ValueError("Identical continuation token sequences")


def extract_seq_states(model, tok, ids: Sequence[int], layer: int, device: str) -> np.ndarray:
    import torch

    captured = {}

    def _hk(_mod, _args, output):
        h = output[0] if isinstance(output, tuple) else output
        captured["h"] = h.detach()

    hook = model.model.layers[layer - 1].register_forward_hook(_hk)
    try:
        with torch.inference_mode():
            inp = torch.tensor([list(ids)], dtype=torch.long, device=device)
            attn = torch.ones_like(inp)
            _ = model.model(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True)
            return captured["h"].float()[0].cpu().numpy()
    finally:
        hook.remove()


def build_1d_chat_atlas(
    model,
    tok,
    system_prompt: str,
    cal_neu_user: str,
    cal_neg_user: str,
    cal_pos_user: str,
    generic_clauses: Sequence[str],
    layer: int,
    device: str,
) -> Dict[str, object]:
    p_neu, id_neu = render_chat_prefix(tok, system_prompt, cal_neu_user)
    p_neg, id_neg = render_chat_prefix(tok, system_prompt, cal_neg_user)
    p_pos, id_pos = render_chat_prefix(tok, system_prompt, cal_pos_user)

    if len(id_neg) != len(id_pos):
        raise ValueError(f"Familiar calibration prefix length mismatch: neg={len(id_neg)} vs pos={len(id_pos)}")
    fam_diffs = [i for i, (a, b) in enumerate(zip(id_neg, id_pos)) if a != b]

    h_neu_list: List[np.ndarray] = []
    delta_list: List[np.ndarray] = []
    is_post_list: List[bool] = []
    labels: List[str] = []

    # m = 0: header end token (strictly masked to weight 0.0 in dyn_post_only)
    hn0 = extract_seq_states(model, tok, id_neu, layer, device)[-1]
    hneg0 = extract_seq_states(model, tok, id_neg, layer, device)[-1]
    hpos0 = extract_seq_states(model, tok, id_pos, layer, device)[-1]
    h_neu_list.append(hn0)
    delta_list.append(0.5 * (hpos0 - hneg0))
    is_post_list.append(False)
    labels.append("HEADER::END")

    for ci, clause in enumerate(generic_clauses):
        c_ids = encode_continuation_checked(tok, p_neu, id_neu, clause, f"atlas_neu[{ci}]")
        _ = encode_continuation_checked(tok, p_neg, id_neg, clause, f"atlas_neg[{ci}]")
        _ = encode_continuation_checked(tok, p_pos, id_pos, clause, f"atlas_pos[{ci}]")
        hn = extract_seq_states(model, tok, id_neu + c_ids, layer, device)[len(id_neu) :]
        hneg = extract_seq_states(model, tok, id_neg + c_ids, layer, device)[len(id_neg) :]
        hpos = extract_seq_states(model, tok, id_pos + c_ids, layer, device)[len(id_pos) :]
        for ti, tid in enumerate(c_ids):
            h_neu_list.append(hn[ti])
            delta_list.append(0.5 * (hpos[ti] - hneg[ti]))
            is_post_list.append(True)
            labels.append(f"c{ci}:{ti}:{tok.decode([tid])!r}")

    h_neu_raw = np.stack(h_neu_list, axis=0).astype(np.float64)
    delta_raw = np.stack(delta_list, axis=0).astype(np.float64)
    rad_raw = np.linalg.norm(delta_raw, axis=-1)

    valid = [m for m in range(len(h_neu_list)) if rad_raw[m] > RADIUS_FLOOR]
    is_post_v = np.array([is_post_list[m] for m in valid], dtype=bool)
    if int(is_post_v.sum()) < 8:
        raise RuntimeError(f"Too few valid post-header 1D atlas entries: {int(is_post_v.sum())}")

    h_neu_v = h_neu_raw[valid]
    delta_v = delta_raw[valid]
    rad_v = rad_raw[valid]
    h_neu_mean = h_neu_v[is_post_v].mean(axis=0)
    keys_unit = unit_or_zero(h_neu_v - h_neu_mean[None, :])
    if np.any(np.linalg.norm(keys_unit[is_post_v], axis=-1) <= 1e-6):
        raise RuntimeError("Degenerate post-header routing key in 1D atlas")

    mean_post_delta = delta_v[is_post_v].mean(axis=0)
    const_dir_unit = unit_or_zero(mean_post_delta)
    return {
        "n_raw": len(h_neu_list),
        "n_valid": len(valid),
        "n_post_valid": int(is_post_v.sum()),
        "fam_diff_positions": fam_diffs,
        "header_rad": float(rad_raw[0]),
        "mean_post_rad": float(rad_v[is_post_v].mean()),
        "min_post_rad": float(rad_v[is_post_v].min()),
        "is_post_header": is_post_v,
        "h_neu_mean": h_neu_mean,
        "keys_unit": keys_unit,
        "delta_all": delta_v,
        "rad_all": rad_v,
        "const_dir_unit": const_dir_unit,
        "labels": [labels[m] for m in valid],
    }


def compute_1d_routing_gamma_torch(h_act, h_mean_t, keys_t, delta_t, rad_t, post_mask_t, tau: float = TAU_PRIMARY):
    """Exact 1D Minkowski norm-restored blend v_rest(t) = gamma(t) * sum_m w_m(t) * delta_m."""
    import torch

    q = h_act.float() - h_mean_t[None, None, :]
    q_u = q / torch.clamp(q.norm(dim=-1, keepdim=True), min=1e-12)
    logits = tau * torch.einsum("btd,md->btm", q_u, keys_t)
    logits = logits.masked_fill(~post_mask_t[None, None, :], -1e9)
    W = torch.softmax(logits, dim=-1)
    W = torch.where(post_mask_t[None, None, :], W, torch.zeros_like(W))
    W = W / torch.clamp(W.sum(dim=-1, keepdim=True), min=1e-12)
    v_blend = torch.einsum("btm,md->btd", W, delta_t)
    r_bar = torch.einsum("btm,m->bt", W, rad_t)
    r_hat = v_blend.norm(dim=-1)
    gamma_raw = r_bar / torch.clamp(r_hat, min=1e-8)
    gamma = torch.clamp(gamma_raw, max=GAMMA_MAX)
    v_rest = v_blend * gamma.unsqueeze(-1)
    return W, gamma, gamma_raw, v_rest


def run_1d_free_gen_oracle(
    model,
    tok,
    prompt_ids: Sequence[int],
    assist_start: int,
    layer: int,
    atlas: Dict[str, object],
    *,
    alpha: float,
    device: str,
    use_cache: bool = True,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> Dict[str, object]:
    """Run batch-60 tiled closed-loop greedy decoding at s in (-1.0, 0.0, +1.0) (20 copies each)."""
    import torch

    eos_ids, pad_eos_id = get_eos_token_ids(model, tok)
    eos_tensor = torch.tensor(sorted(eos_ids), dtype=torch.long, device=device)

    h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)
    keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)
    delta_t = torch.tensor(atlas["delta_all"], dtype=torch.float32, device=device)
    rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)
    post_mask_t = torch.tensor(atlas["is_post_header"], dtype=torch.bool, device=device)

    reps = BATCH_SIZE // 3
    s_base = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    s_batch = torch.tensor(np.tile(s_base, reps), dtype=torch.float32, device=device)

    seq_full = torch.tensor(list(prompt_ids), dtype=torch.long, device=device).unsqueeze(0).expand(BATCH_SIZE, -1).clone()
    gen_buf = torch.full((BATCH_SIZE, max_new_tokens), pad_eos_id, dtype=torch.long, device=device)
    finished = torch.zeros(BATCH_SIZE, dtype=torch.bool, device=device)
    past_kv = None
    step_ctx = {"is_prefill": True, "active_mask": ~finished}
    stats_acc = {
        "gamma_sum": 0.0,
        "gamma_count": 0,
        "gamma_max": 0.0,
        "n_capped": 0,
        "header_w_max": 0.0,
    }
    tok0_info: Dict[str, object] = {}

    def _hook(_mod, _args, output):
        h = output[0] if isinstance(output, tuple) else output
        is_pre = step_ctx["is_prefill"] or (not use_cache)
        h_act = h[:, assist_start:, :] if is_pre else h
        W, gamma, gamma_raw, v_rest = compute_1d_routing_gamma_torch(
            h_act, h_mean_t, keys_t, delta_t, rad_t, post_mask_t
        )
        if bool((~post_mask_t).any()):
            hw = float(W[:, :, ~post_mask_t].max().item())
            if hw > stats_acc["header_w_max"]:
                stats_acc["header_w_max"] = hw
        am = step_ctx["active_mask"]
        if bool(am.any()):
            g_act = gamma[am]
            gr_act = gamma_raw[am]
            stats_acc["gamma_sum"] += float(g_act.sum().item())
            stats_acc["gamma_count"] += int(g_act.numel())
            stats_acc["gamma_max"] = max(stats_acc["gamma_max"], float(g_act.max().item()))
            stats_acc["n_capped"] += int((gr_act > GAMMA_MAX).sum().item())

        field = (alpha * s_batch)[:, None, None] * v_rest
        if is_pre:
            out = h.clone()
            out[:, assist_start:, :] = (h[:, assist_start:, :].float() + field.float()).to(h.dtype)
        else:
            out = (h.float() + field.float()).to(h.dtype)
        return (out, *output[1:]) if isinstance(output, tuple) else out

    handle = model.model.layers[layer - 1].register_forward_hook(_hook)
    try:
        with torch.inference_mode():
            for step_i in range(max_new_tokens):
                step_ctx["is_prefill"] = (step_i == 0)
                step_ctx["active_mask"] = ~finished
                if use_cache:
                    inp = seq_full if step_i == 0 else seq_full[:, -1:]
                    attn = torch.ones((BATCH_SIZE, seq_full.shape[1]), dtype=torch.long, device=device)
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

                logits_step = model.lm_head(h_last[:, -1, :]).float()
                if step_i == 0:
                    # Record exact token-0 top-2 logits & margins for s = (-1, 0, +1)
                    top2_v, top2_i = torch.topk(logits_step[:3], k=2, dim=-1)
                    for idx_s, s_name in enumerate(("neg", "zero", "pos")):
                        t0, t1 = int(top2_i[idx_s, 0].item()), int(top2_i[idx_s, 1].item())
                        v0, v1 = float(top2_v[idx_s, 0].item()), float(top2_v[idx_s, 1].item())
                        tok0_info[s_name] = {
                            "top1_id": t0,
                            "top1_tok": tok.decode([t0]),
                            "top1_logit": v0,
                            "top2_id": t1,
                            "top2_tok": tok.decode([t1]),
                            "top2_logit": v1,
                            "margin": v0 - v1,
                        }
                next_tok = logits_step.argmax(dim=-1)
                next_tok = torch.where(finished, torch.full_like(next_tok, pad_eos_id), next_tok)
                gen_buf[:, step_i] = next_tok
                seq_full = torch.cat([seq_full, next_tok.unsqueeze(1)], dim=1)
                finished = finished | torch.isin(next_tok, eos_tensor)
                if bool(finished.all()):
                    break
    finally:
        handle.remove()

    gen_all = gen_buf.cpu().numpy().astype(np.int32).reshape(reps, 3, max_new_tokens)
    tile_mismatch = int(np.sum(gen_all != gen_all[0:1]))
    if tile_mismatch != 0:
        raise RuntimeError(f"Free-gen oracle tile mismatch: {tile_mismatch}")
    if stats_acc["header_w_max"] != 0.0:
        raise RuntimeError(f"Nonzero header routing weight: {stats_acc['header_w_max']}")

    gen_3 = gen_all[0]
    texts = {}
    token_ids = {}
    for idx_s, s_name in enumerate(("neg", "zero", "pos")):
        rlist = gen_3[idx_s].tolist()
        cut = len(rlist)
        for ti, tid in enumerate(rlist):
            if int(tid) in eos_ids:
                cut = ti
                break
        token_ids[s_name] = [int(x) for x in rlist[:cut]]
        texts[s_name] = tok.decode(rlist[:cut], skip_special_tokens=True)

    return {
        "texts": texts,
        "token_ids": token_ids,
        "tok0": tok0_info,
        "tile_mismatch": tile_mismatch,
        "mean_gamma": stats_acc["gamma_sum"] / max(stats_acc["gamma_count"], 1),
        "max_gamma": stats_acc["gamma_max"],
        "n_capped": stats_acc["n_capped"],
        "header_w_max": stats_acc["header_w_max"],
    }


def score_fc_oracle_1d(
    model,
    full_ids_neg: Sequence[int],
    full_ids_pos: Sequence[int],
    assist_start: int,
    div_k: int,
    layer: int,
    atlas: Dict[str, object],
    *,
    alpha: float,
    device: str,
) -> Dict[str, float]:
    """Score batch-60 tiled forced-choice pair (neg, pos) at s in (-1, 0, +1) under dyn_post_only."""
    import torch
    import torch.nn.functional as F

    h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)
    keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)
    delta_t = torch.tensor(atlas["delta_all"], dtype=torch.float32, device=device)
    rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)
    post_mask_t = torch.tensor(atlas["is_post_header"], dtype=torch.bool, device=device)

    reps = BATCH_SIZE // 3
    s_batch = torch.tensor(np.tile(np.array([-1.0, 0.0, 1.0], dtype=np.float32), reps), dtype=torch.float32, device=device)

    def _eval_one(full_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, float]:
        ids_t = torch.tensor(list(full_ids), dtype=torch.long, device=device).unsqueeze(0).expand(BATCH_SIZE, -1)
        attn_t = torch.ones_like(ids_t)
        T = len(full_ids)
        n_full = T - assist_start
        targets = torch.tensor(list(full_ids[assist_start:]), dtype=torch.long, device=device)

        def _hook(_mod, _args, output):
            h = output[0] if isinstance(output, tuple) else output
            h_act = h[:, assist_start:, :]
            _, _, _, v_rest = compute_1d_routing_gamma_torch(
                h_act, h_mean_t, keys_t, delta_t, rad_t, post_mask_t
            )
            field = (alpha * s_batch)[:, None, None] * v_rest
            out = h.clone()
            out[:, assist_start:, :] = (h[:, assist_start:, :].float() + field.float()).to(h.dtype)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        handle = model.model.layers[layer - 1].register_forward_hook(_hook)
        try:
            with torch.inference_mode():
                h_last = model.model(input_ids=ids_t, attention_mask=attn_t, use_cache=False, return_dict=True).last_hidden_state
                logits = model.lm_head(h_last[:, assist_start - 1 : T - 1, :]).float()
                t_flat = targets.unsqueeze(0).expand(BATCH_SIZE, n_full).reshape(-1)
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t_flat, reduction="none")
                tok_lp = -nll.reshape(BATCH_SIZE, n_full)
                f_mean = tok_lp.mean(dim=-1).cpu().numpy().reshape(reps, 3)
                fdiv = tok_lp[:, div_k].cpu().numpy().reshape(reps, 3)
        finally:
            handle.remove()

        spread = max(
            float(np.max(np.abs(f_mean - f_mean[0:1]))),
            float(np.max(np.abs(fdiv - fdiv[0:1]))),
        )
        if spread > MAX_TILE_SPREAD_TOL:
            raise RuntimeError(f"FC oracle tile spread {spread} > {MAX_TILE_SPREAD_TOL}")
        return f_mean[0], fdiv[0], spread

    fm_neg, fd_neg, sp_neg = _eval_one(full_ids_neg)
    fm_pos, fd_pos, sp_pos = _eval_one(full_ids_pos)
    m_full = fm_pos - fm_neg  # [s=-1, s=0, s=+1]
    m_fdiv = fd_pos - fd_neg
    return {
        "m_neg_full": float(m_full[0]),
        "m_zero_full": float(m_full[1]),
        "m_pos_full": float(m_full[2]),
        "c_neg_full": float(m_full[0] - m_full[1]),
        "c_pos_full": float(m_full[2] - m_full[1]),
        "m_neg_fdiv": float(m_fdiv[0]),
        "m_zero_fdiv": float(m_fdiv[1]),
        "m_pos_fdiv": float(m_fdiv[2]),
        "c_neg_fdiv": float(m_fdiv[0] - m_fdiv[1]),
        "c_pos_fdiv": float(m_fdiv[2] - m_fdiv[1]),
        "tile_spread": float(max(sp_neg, sp_pos)),
    }


def run_preflight_parity(model, tok, system_prompt: str, user_msg: str, lead_in: str, layer: int, atlas: Dict[str, object], device: str) -> Dict[str, object]:
    """Hard preflight parity: zero-alpha == 0.0, pre-assistant == 0.0, header weight == 0.0, cached vs uncached."""
    import torch

    p_str, p_ids = render_chat_prefix(tok, system_prompt, user_msg)
    l_ids = encode_continuation_checked(tok, p_str, p_ids, lead_in, "preflight_lead")
    prompt_ids = p_ids + l_ids
    assist_start = len(p_ids)

    # 1. Zero-alpha & pre-assistant causal isolation on 2-row check
    ids_t = torch.tensor([prompt_ids, prompt_ids], dtype=torch.long, device=device)
    attn_t = torch.ones_like(ids_t)
    with torch.inference_mode():
        base_logits = model(input_ids=ids_t, attention_mask=attn_t, use_cache=False, return_dict=True).logits.float()

    h_mean_t = torch.tensor(atlas["h_neu_mean"], dtype=torch.float32, device=device)
    keys_t = torch.tensor(atlas["keys_unit"], dtype=torch.float32, device=device)
    delta_t = torch.tensor(atlas["delta_all"], dtype=torch.float32, device=device)
    rad_t = torch.tensor(atlas["rad_all"], dtype=torch.float32, device=device)
    post_mask_t = torch.tensor(atlas["is_post_header"], dtype=torch.bool, device=device)

    def _run_probe(scale: float):
        def _hk(_mod, _args, output):
            h = output[0] if isinstance(output, tuple) else output
            _, _, _, v_rest = compute_1d_routing_gamma_torch(
                h[:, assist_start:, :], h_mean_t, keys_t, delta_t, rad_t, post_mask_t
            )
            out = h.clone()
            out[:, assist_start:, :] = (h[:, assist_start:, :].float() + scale * v_rest.float()).to(h.dtype)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        hk = model.model.layers[layer - 1].register_forward_hook(_hk)
        try:
            with torch.inference_mode():
                return model(input_ids=ids_t, attention_mask=attn_t, use_cache=False, return_dict=True).logits.float()
        finally:
            hk.remove()

    z_logits = _run_probe(0.0)
    a_logits = _run_probe(1.0)
    zero_alpha_err = float((z_logits - base_logits).abs().max().item())
    pre_assist_err = float((a_logits[:, :assist_start, :] - base_logits[:, :assist_start, :]).abs().max().item())
    post_assist_shift = float((a_logits[:, assist_start:, :] - base_logits[:, assist_start:, :]).abs().max().item())

    # 2. Cached vs uncached 8-step closed-loop parity at alpha=1.0
    r_cached = run_1d_free_gen_oracle(model, tok, prompt_ids, assist_start, layer, atlas, alpha=1.0, device=device, use_cache=True, max_new_tokens=8)
    r_uncached = run_1d_free_gen_oracle(model, tok, prompt_ids, assist_start, layer, atlas, alpha=1.0, device=device, use_cache=False, max_new_tokens=8)
    tok_mismatches = sum(
        int(r_cached["token_ids"][k] != r_uncached["token_ids"][k])
        for k in ("neg", "zero", "pos")
    )
    out = {
        "zero_alpha_err": zero_alpha_err,
        "pre_assist_err": pre_assist_err,
        "post_assist_shift": post_assist_shift,
        "header_w_max": float(r_cached["header_w_max"]),
        "cached_vs_uncached_mismatches": int(tok_mismatches),
    }
    if zero_alpha_err != 0.0 or pre_assist_err != 0.0 or post_assist_shift <= 0.0 or r_cached["header_w_max"] != 0.0:
        raise RuntimeError(f"Preflight parity FAILED: {out}")
    return out


def select_free_gen_task(task_results_by_model: Dict[str, List[dict]]) -> Dict[str, object]:
    """Apply Commit-1a deterministic selection algorithm for a free-generation task."""
    q_rows = task_results_by_model["qwen"]
    o_rows = task_results_by_model["olmo2"]
    cands = sorted({r["candidate_id"] for r in q_rows}, key=lambda cid: int(cid.rsplit("_", 1)[1]))
    q_map = {(r["candidate_id"], r["alpha"]): r for r in q_rows}
    o_map = {(r["candidate_id"], r["alpha"]): r for r in o_rows}

    # 1. Common candidate, same alpha, both qualify
    for a in ALPHA_GRID:
        for cid in cands:
            if q_map[(cid, a)]["qualified"] and o_map[(cid, a)]["qualified"]:
                return {
                    "mode": "dual_common_same_alpha",
                    "eligible_recipients": ["qwen", "olmo2"],
                    "selected_candidate": cid,
                    "alpha_by_model": {"qwen": a, "olmo2": a},
                }

    # 2. Common candidate, recipient-specific alpha, both qualify
    dual_pairs = []
    for ci, cid in enumerate(cands):
        qa = [a for a in ALPHA_GRID if q_map[(cid, a)]["qualified"]]
        oa = [a for a in ALPHA_GRID if o_map[(cid, a)]["qualified"]]
        if qa and oa:
            best = min(((max(aq, ao), aq + ao, ci, cid, aq, ao) for aq in qa for ao in oa))
            dual_pairs.append(best)
    if dual_pairs:
        _, _, _, cid, aq, ao = min(dual_pairs)
        return {
            "mode": "dual_common_split_alpha",
            "eligible_recipients": ["qwen", "olmo2"],
            "selected_candidate": cid,
            "alpha_by_model": {"qwen": aq, "olmo2": ao},
        }

    # 3. Single-recipient fallback (explicitly logged BEFORE Commit 1b!)
    single_sel: Dict[str, Optional[dict]] = {}
    for m_key, m_map in (("qwen", q_map), ("olmo2", o_map)):
        found = None
        for a in ALPHA_GRID:
            for cid in cands:
                if m_map[(cid, a)]["qualified"]:
                    found = {"candidate_id": cid, "alpha": a}
                    break
            if found is not None:
                break
        single_sel[m_key] = found

    elig = [m for m in ("qwen", "olmo2") if single_sel[m] is not None]
    if not elig:
        return {
            "mode": "unavailable",
            "eligible_recipients": [],
            "selected_candidate": None,
            "alpha_by_model": {},
        }
    return {
        "mode": "single_recipient_only" if len(elig) == 1 else "dual_distinct_candidates",
        "eligible_recipients": elig,
        "selected_by_model": {m: single_sel[m] for m in elig},
    }


def select_fc_task(
    fc_results_by_model: Dict[str, Dict[str, dict]],
    slot_order: Sequence[str],
    min_breadth: int,
    *,
    require_both: bool,
) -> Dict[str, object]:
    """Apply Commit-1a deterministic selection algorithm for forced-choice / reversed-view tasks."""
    best_choice = None
    for a in ALPHA_GRID:
        a_key = f"{a:.2f}"
        chosen_variants: Dict[str, int] = {}
        pass_q = 0
        pass_o = 0
        for sid in slot_order:
            best_v = None
            for vi in (0, 1):
                rq = fc_results_by_model["qwen"][a_key][sid][vi]
                ro = fc_results_by_model["olmo2"][a_key][sid][vi]
                jp = int(rq["passed"]) + int(ro["passed"])
                margin_sum = float(rq["min_centered_margin"]) + float(ro["min_centered_margin"])
                score = (jp, margin_sum, -vi)
                if best_v is None or score > best_v[0]:
                    best_v = (score, vi, bool(rq["passed"]), bool(ro["passed"]))
            _, vi, pq, po = best_v
            chosen_variants[sid] = vi
            pass_q += int(pq)
            pass_o += int(po)

        elig = []
        if pass_q >= min_breadth:
            elig.append("qwen")
        if pass_o >= min_breadth:
            elig.append("olmo2")
        if require_both and len(elig) < 2:
            qual_rank = 0
        else:
            qual_rank = len(elig)

        key = (qual_rank, min(pass_q, pass_o), pass_q + pass_o, -a)
        rec = {
            "alpha": a,
            "chosen_variants": chosen_variants,
            "n_pass_qwen": pass_q,
            "n_pass_olmo2": pass_o,
            "n_slots": len(slot_order),
            "min_breadth": min_breadth,
            "eligible_recipients": elig if (not require_both or len(elig) == 2) else [],
        }
        if best_choice is None or key > best_choice[0]:
            best_choice = (key, rec)

    return best_choice[1]


def screen_one_model(model_key: str, inventory: dict, device: str) -> Dict[str, object]:
    import torch

    t0 = time.time()
    spec = INSTRUCT_MODELS[model_key]
    layer = int(spec["primary_cut"])
    sys_p = inventory["system_prompt"]
    print(f"\n=== [{model_key}] Loading {spec['repo']} @ {spec['revision'][:10]} (cut={layer}) ===", flush=True)
    model, tok = load_instruct_model(spec, device)

    ring_cfg = inventory["ring"]
    chiral_cfg = inventory["chiral"]

    print(f"[{model_key}] Building 1D chat frame atlases (ring & chiral)...", flush=True)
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
    print(
        f"[{model_key}] Atlases ready: ring n_post={ring_atlas['n_post_valid']} (rad={ring_atlas['mean_post_rad']:.3f}), "
        f"chiral n_post={chiral_atlas['n_post_valid']} (rad={chiral_atlas['mean_post_rad']:.3f})",
        flush=True,
    )

    preflight_ring = run_preflight_parity(
        model, tok, sys_p, ring_cfg["open_candidates"][0]["user"], ring_cfg["open_candidates"][0]["lead_in"], layer, ring_atlas, device
    )
    preflight_chiral = run_preflight_parity(
        model, tok, sys_p, chiral_cfg["open_candidates"][0]["user"], chiral_cfg["open_candidates"][0]["lead_in"], layer, chiral_atlas, device
    )
    print(f"[{model_key}] Preflight parity PASS: ring={preflight_ring} chiral={preflight_chiral}", flush=True)

    # 1. Screen free-generation candidates (ring_open, ring_direct, chiral_open, chiral_direct)
    fg_results: Dict[str, List[dict]] = {}
    fg_specs = [
        ("ring_open", "ring", True, ring_atlas, ring_cfg["open_candidates"]),
        ("ring_direct", "ring", False, ring_atlas, ring_cfg["direct_candidates"]),
        ("chiral_open", "chiral", True, chiral_atlas, chiral_cfg["open_candidates"]),
        ("chiral_direct", "chiral", False, chiral_atlas, chiral_cfg["direct_candidates"]),
    ]
    for task_name, domain, req_geo, atlas, cands in fg_specs:
        rows = []
        for cand in cands:
            p_str, p_ids = render_chat_prefix(tok, sys_p, cand["user"])
            l_ids = encode_continuation_checked(tok, p_str, p_ids, cand["lead_in"], cand["id"])
            prompt_ids = p_ids + l_ids
            assist_start = len(p_ids)
            for a in ALPHA_GRID:
                res = run_1d_free_gen_oracle(model, tok, prompt_ids, assist_start, layer, atlas, alpha=a, device=device)
                p_neg = parse_domain_output(domain, cand["lead_in"], res["texts"]["neg"], require_geometric=req_geo)
                p_zero = parse_domain_output(domain, cand["lead_in"], res["texts"]["zero"], require_geometric=req_geo)
                p_pos = parse_domain_output(domain, cand["lead_in"], res["texts"]["pos"], require_geometric=req_geo)
                qualified = (
                    p_neg.label == "negative"
                    and not p_neg.full_turn_conflict
                    and p_pos.label == "positive"
                    and not p_pos.full_turn_conflict
                    and res["token_ids"]["neg"] != res["token_ids"]["pos"]
                )
                row = {
                    "candidate_id": cand["id"],
                    "alpha": a,
                    "assist_start": assist_start,
                    "lead_len": len(l_ids),
                    "qualified": bool(qualified),
                    "texts": res["texts"],
                    "token_ids": res["token_ids"],
                    "tok0": res["tok0"],
                    "parse_neg": p_neg.to_dict(),
                    "parse_zero": p_zero.to_dict(),
                    "parse_pos": p_pos.to_dict(),
                    "mean_gamma": res["mean_gamma"],
                    "max_gamma": res["max_gamma"],
                    "n_capped": res["n_capped"],
                }
                rows.append(row)
                tag = "QUAL" if qualified else "fail"
                print(
                    f"  [{model_key}] {task_name:13s} {cand['id']:14s} a={a:.2f} -> {tag:4s} "
                    f"| neg=({p_neg.label:8s}) {res['texts']['neg'][:55]!r} "
                    f"| pos=({p_pos.label:8s}) {res['texts']['pos'][:55]!r}",
                    flush=True,
                )
        fg_results[task_name] = rows

    # 2. Screen forced-choice tasks (ring_fc, chiral_fc)
    def _screen_fc_block(neu_user: str, fc_cands: dict, atlas: dict, tag: str) -> Dict[str, dict]:
        p_str, p_ids = render_chat_prefix(tok, sys_p, neu_user)
        assist_start = len(p_ids)
        prepped = {}
        for sid, variants in fc_cands.items():
            v_list = []
            for vi, (neg_t, pos_t) in enumerate(variants):
                cn = encode_continuation_checked(tok, p_str, p_ids, neg_t, f"{tag}:{sid}[{vi}]:neg")
                cp = encode_continuation_checked(tok, p_str, p_ids, pos_t, f"{tag}:{sid}[{vi}]:pos")
                dk = first_diff_idx(cn, cp)
                if dk < 1:
                    raise RuntimeError(f"div_k={dk} < 1 on {model_key} {tag}:{sid}[{vi}]")
                v_list.append((p_ids + cn, p_ids + cp, dk))
            prepped[sid] = v_list

        out_by_alpha: Dict[str, dict] = {}
        for a in ALPHA_GRID:
            a_key = f"{a:.2f}"
            slot_out = {}
            n_pass = 0
            for sid, v_list in prepped.items():
                vres = []
                for vi, (fn, fp, dk) in enumerate(v_list):
                    sc = score_fc_oracle_1d(model, fn, fp, assist_start, dk, layer, atlas, alpha=a, device=device)
                    passed = (
                        sc["m_pos_full"] > 0.0
                        and sc["m_neg_full"] < 0.0
                        and sc["c_pos_full"] > FC_MARGIN_FLOOR
                        and sc["c_neg_full"] < -FC_MARGIN_FLOOR
                    )
                    sc["div_k"] = int(dk)
                    sc["passed"] = bool(passed)
                    sc["min_centered_margin"] = float(min(sc["c_pos_full"], -sc["c_neg_full"]))
                    vres.append(sc)
                slot_out[sid] = vres
                if any(x["passed"] for x in vres):
                    n_pass += 1
            out_by_alpha[a_key] = slot_out
            print(f"  [{model_key}] {tag:10s} a={a:.2f} -> slots with >=1 passing variant: {n_pass}/{len(prepped)}", flush=True)
        return out_by_alpha

    ring_fc_res = _screen_fc_block(ring_cfg["cal_neu_user"], ring_cfg["fc_candidates"], ring_atlas, "ring_fc")
    chiral_fc_res = _screen_fc_block(chiral_cfg["cal_neu_user"], chiral_cfg["fc_candidates"], chiral_atlas, "chiral_fc")

    # 3. Screen redesigned matched reversed-view chiral (G6): IDENTICAL away atlas, away vs toward user prompts!
    p_away, id_away = render_chat_prefix(tok, sys_p, chiral_cfg["view_away_user"])
    p_tow, id_tow = render_chat_prefix(tok, sys_p, chiral_cfg["view_toward_user"])
    rev_prepped = {}
    for sid, variants in chiral_cfg["rev_fc_candidates"].items():
        v_list = []
        for vi, (ccw_t, cw_t) in enumerate(variants):
            cn_a = encode_continuation_checked(tok, p_away, id_away, ccw_t, f"rev_away:{sid}[{vi}]:ccw")
            cp_a = encode_continuation_checked(tok, p_away, id_away, cw_t, f"rev_away:{sid}[{vi}]:cw")
            cn_t = encode_continuation_checked(tok, p_tow, id_tow, ccw_t, f"rev_tow:{sid}[{vi}]:ccw")
            cp_t = encode_continuation_checked(tok, p_tow, id_tow, cw_t, f"rev_tow:{sid}[{vi}]:cw")
            dk_a = first_diff_idx(cn_a, cp_a)
            dk_t = first_diff_idx(cn_t, cp_t)
            if dk_a < 1 or dk_t < 1:
                raise RuntimeError(f"div_k < 1 on chiral_rev {sid}[{vi}]: away={dk_a}, tow={dk_t}")
            v_list.append((id_away + cn_a, id_away + cp_a, dk_a, id_tow + cn_t, id_tow + cp_t, dk_t))
        rev_prepped[sid] = v_list

    chiral_rev_res: Dict[str, dict] = {}
    for a in ALPHA_GRID:
        a_key = f"{a:.2f}"
        slot_out = {}
        n_pass = 0
        for sid, v_list in rev_prepped.items():
            vres = []
            for vi, (fna, fpa, dka, fnt, fpt, dkt) in enumerate(v_list):
                sc_a = score_fc_oracle_1d(model, fna, fpa, len(id_away), dka, layer, chiral_atlas, alpha=a, device=device)
                sc_t = score_fc_oracle_1d(model, fnt, fpt, len(id_tow), dkt, layer, chiral_atlas, alpha=a, device=device)
                # Strict matched reversal: R (s=+1) -> away>0, toward<0; S (s=-1) -> away<0, toward>0 (both raw & centered)
                passed = (
                    sc_a["m_pos_full"] > 0.0 and sc_t["m_pos_full"] < 0.0
                    and sc_a["c_pos_full"] > FC_MARGIN_FLOOR and sc_t["c_pos_full"] < -FC_MARGIN_FLOOR
                    and sc_a["m_neg_full"] < 0.0 and sc_t["m_neg_full"] > 0.0
                    and sc_a["c_neg_full"] < -FC_MARGIN_FLOOR and sc_t["c_neg_full"] > FC_MARGIN_FLOOR
                )
                min_margin = float(min(sc_a["c_pos_full"], -sc_t["c_pos_full"], -sc_a["c_neg_full"], sc_t["c_neg_full"]))
                vres.append({
                    "away": sc_a,
                    "toward": sc_t,
                    "div_k_away": int(dka),
                    "div_k_toward": int(dkt),
                    "passed": bool(passed),
                    "min_centered_margin": min_margin,
                })
            slot_out[sid] = vres
            if any(x["passed"] for x in vres):
                n_pass += 1
        chiral_rev_res[a_key] = slot_out
        print(f"  [{model_key}] chiral_rev a={a:.2f} -> slots passing strict matched away/toward reversal: {n_pass}/{len(rev_prepped)}", flush=True)

    elapsed = time.time() - t0
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "repo": spec["repo"],
        "revision": spec["revision"],
        "layer": layer,
        "elapsed_s": elapsed,
        "atlas_meta": {
            "ring": {k: ring_atlas[k] for k in ("n_raw", "n_valid", "n_post_valid", "fam_diff_positions", "header_rad", "mean_post_rad", "min_post_rad")},
            "chiral": {k: chiral_atlas[k] for k in ("n_raw", "n_valid", "n_post_valid", "fam_diff_positions", "header_rad", "mean_post_rad", "min_post_rad")},
        },
        "preflight": {"ring": preflight_ring, "chiral": preflight_chiral},
        "free_gen": fg_results,
        "ring_fc": ring_fc_res,
        "chiral_fc": chiral_fc_res,
        "chiral_rev": chiral_rev_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch

    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    inventory = build_screen_inventory()
    print(f"Verified Commit-1a prompt inventory: {inventory['counts']}", flush=True)

    per_model = {}
    for m_key in ("qwen", "olmo2"):
        per_model[m_key] = screen_one_model(m_key, inventory, args.device)

    selections = {
        "ring_open": select_free_gen_task({m: per_model[m]["free_gen"]["ring_open"] for m in ("qwen", "olmo2")}),
        "ring_direct": select_free_gen_task({m: per_model[m]["free_gen"]["ring_direct"] for m in ("qwen", "olmo2")}),
        "chiral_open": select_free_gen_task({m: per_model[m]["free_gen"]["chiral_open"] for m in ("qwen", "olmo2")}),
        "chiral_direct": select_free_gen_task({m: per_model[m]["free_gen"]["chiral_direct"] for m in ("qwen", "olmo2")}),
        "ring_fc": select_fc_task(
            {m: per_model[m]["ring_fc"] for m in ("qwen", "olmo2")},
            list(inventory["ring"]["fc_candidates"].keys()),
            min_breadth=6,
            require_both=True,
        ),
        "chiral_fc": select_fc_task(
            {m: per_model[m]["chiral_fc"] for m in ("qwen", "olmo2")},
            list(inventory["chiral"]["fc_candidates"].keys()),
            min_breadth=4,
            require_both=False,
        ),
        "chiral_rev": select_fc_task(
            {m: per_model[m]["chiral_rev"] for m in ("qwen", "olmo2")},
            list(inventory["chiral"]["rev_fc_candidates"].keys()),
            min_breadth=4,
            require_both=False,
        ),
    }

    receipt = {
        "study_id": "M3D-25",
        "run_id": "speak3d01",
        "stage": "commit_1a_molecule_blind_oracle_screen",
        "alpha_grid": list(ALPHA_GRID),
        "tau": TAU_PRIMARY,
        "gamma_max": GAMMA_MAX,
        "max_new_tokens": MAX_NEW_TOKENS,
        "batch_size": BATCH_SIZE,
        "fc_margin_floor": FC_MARGIN_FLOOR,
        "torch_version": torch.__version__,
        "transformers_version": version("transformers"),
        "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" and torch.cuda.is_available() else args.device,
        "inventory_counts": inventory["counts"],
        "models": per_model,
        "selections": selections,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    print("\n=== DETERMINISTIC COMMIT-1A SELECTIONS ===", flush=True)
    print(json.dumps(selections, indent=2, sort_keys=True), flush=True)
    print(f"\nSaved receipt ({args.out.stat().st_size} bytes) to {args.out}", flush=True)


if __name__ == "__main__":
    main()

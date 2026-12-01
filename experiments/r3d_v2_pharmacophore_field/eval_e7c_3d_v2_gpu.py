#!/usr/bin/env python3
"""
R3D v2 Calibrated High-Rank Live 5-LLM Causal Steering Harness (V2-H8)
======================================================================
Addresses EVERY Opus H8 v1.1 P1/P2 finding AND tests ALL four steering upgrades:
  1. High-Rank Diffusion Nystrom (`D = 256`, val-tuned `D* in {32, 64, 128, 192, 256}`)
     on Lean-4 Schur-product fusion `K_2D * K_R3D_v2` (plus `Lohe D=96` ablation!).
  2. Train/Val Null-Calibrated PMI Readout:
       S_pmi[p, c] = S[p, c] - mean_{v in val} S_val_cross_null[v, c]
     fit STRICTLY on validation-set cross-class null (ZERO test leakage!) — eliminates
     high-prior sink-class collapse while reporting BOTH `raw` AND `pmi` metrics!
  3. Exact On-Manifold Cross-Class Donor-Permutation Null (`DONOR_CROSS_CLASS_PERM_NULL`,
     fixes Opus P2-4!): passes an actual held-out different-class donor's `Z` vector
     through the EXACT SAME fitted Procrustes map `mp`!
  4. Fine-Grained ATC-3 Mechanism Sub-Class Readout (`29` clinical mechanism names on
     `MECH_TEMPLATE` — fixes Opus P1-1 by testing sub-class mechanism steering!).
  5. Two-Way Donor-Cluster x Base-Cluster Bayesian Bootstrap (fixes Opus P2-1!),
     val-only hook sanity gate (5 val pairs, fixes Opus P2-6!), explicit `sdpa`
     attention backend, full environment/torch/transformers/GPU/CUDA logging,
     exact 40-char HF commit SHAs, full sorted-vocab hashes, and per-model script SHA!
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import transformers
from scipy.linalg import orthogonal_procrustes
from transformers import AutoModelForCausalLM, AutoTokenizer

CORE_LLMS: Dict[str, Tuple[str, int]] = {
    "llama3_8b": ("unsloth/Meta-Llama-3.1-8B", 7),
    "qwen25_7b": ("Qwen/Qwen2.5-7B", 8),
    "gemma2_9b": ("unsloth/gemma-2-9b", 12),
    "mistral_7b": ("mistralai/Mistral-7B-v0.1", 9),
    "falcon3_7b": ("tiiuae/Falcon3-7B-Base", 6),
}


def l2_norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def resolve_hf_commit_sha(repo_id: str, model: Any) -> str:
    rev = getattr(model.config, "_commit_hash", None)
    if isinstance(rev, str) and len(rev) >= 7 and rev != "unknown":
        return rev
    try:
        from huggingface_hub import HfApi
        sha = HfApi().model_info(repo_id).sha
        if isinstance(sha, str) and len(sha) >= 7:
            return sha
    except Exception:
        pass
    try:
        from huggingface_hub import snapshot_download
        snap_dir = Path(snapshot_download(repo_id, local_files_only=True))
        if snap_dir.parent.name == "snapshots" and len(snap_dir.name) >= 7:
            return snap_dir.name
    except Exception:
        pass
    return "unresolved"


def locate_subject_last_token(tokenizer: Any, template: str, subject: str) -> Tuple[List[int], int]:
    char_start = template.index("{}")
    prompt = template.format(subject)
    char_end = char_start + len(subject)
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
    input_ids: List[int] = list(enc["input_ids"])
    offsets: List[Tuple[int, int]] = list(enc["offset_mapping"])
    overlapping = [idx for idx, (s, e) in enumerate(offsets) if e > s and s < char_end and e > char_start]
    if not overlapping:
        raise RuntimeError(f"No overlapping tokens for {subject!r} in {prompt!r}")
    last_tok = overlapping[-1]
    assert last_tok < len(input_ids) - 1
    assert offsets[last_tok][1] <= char_end
    return input_ids, last_tok


def tokenize_class_suffixes_joint(
    tokenizer: Any,
    sample_prompts: List[str],
    sample_p_ids: List[List[int]],
    class_texts: List[str],
) -> List[List[int]]:
    p0, ids0 = sample_prompts[0], sample_p_ids[0]
    p0_len = len(ids0)
    suffixes: List[List[int]] = []
    for ct in class_texts:
        cand = ct.replace("-", " ")
        full0 = list(tokenizer(p0 + " " + cand, add_special_tokens=True)["input_ids"])
        assert len(full0) > p0_len and full0[:p0_len] == ids0
        suf = full0[p0_len:]
        for pj, idsj in zip(sample_prompts[1:5], sample_p_ids[1:5]):
            fullj = list(tokenizer(pj + " " + cand, add_special_tokens=True)["input_ids"])
            assert fullj[: len(idsj)] == idsj and fullj[len(idsj) :] == suf
        suffixes.append(suf)
    return suffixes


class CenteredShellProcrustes:
    """Exact proven E7c Centered-Shell PCA + Orthogonal Procrustes R in O(D)."""

    def __init__(self, D: int) -> None:
        self.D = int(D)
        self.mz: Optional[np.ndarray] = None
        self.mh: Optional[np.ndarray] = None
        self.Vz: Optional[np.ndarray] = None
        self.Vh: Optional[np.ndarray] = None
        self.R: Optional[np.ndarray] = None
        self.r_proj: float = 1.0

    def fit(self, Z_tr: np.ndarray, H_tr: np.ndarray) -> "CenteredShellProcrustes":
        self.mz = Z_tr.mean(axis=0, keepdims=True)
        self.mh = H_tr.mean(axis=0, keepdims=True)
        Zc = Z_tr - self.mz
        Hc = H_tr - self.mh
        _, _, Vtz = np.linalg.svd(Zc, full_matrices=False)
        _, _, Vth = np.linalg.svd(Hc, full_matrices=False)
        d = min(self.D, Vtz.shape[0], Vth.shape[0], len(Z_tr) - 1)
        self.D = d
        self.Vz = Vtz[:d].T
        self.Vh = Vth[:d].T
        Ap = Zc @ self.Vz
        Bp = Hc @ self.Vh
        self.r_proj = float(np.mean(np.linalg.norm(Bp, axis=1)))
        self.R, _ = orthogonal_procrustes(Ap, Bp)
        return self

    def transform(self, Z: np.ndarray) -> np.ndarray:
        assert self.R is not None and self.Vz is not None and self.Vh is not None
        mapped = ((Z - self.mz) @ self.Vz) @ self.R
        return self.mh + (self.r_proj * l2_norm(mapped)) @ self.Vh.T


def get_layer_module(model: Any, layer_idx: int) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers[layer_idx]
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h[layer_idx]
    raise RuntimeError(f"Unsupported architecture: {type(model)}")


@torch.no_grad()
def extract_subject_last_token_hidden(
    model: Any,
    all_prompt_ids: List[List[int]],
    all_subj_idxs: List[int],
    layer_idx: int,
    batch_size: int = 32,
) -> np.ndarray:
    device = next(model.parameters()).device
    by_key: Dict[Tuple[int, int], List[Tuple[int, List[int]]]] = defaultdict(list)
    for idx, (ids, si) in enumerate(zip(all_prompt_ids, all_subj_idxs)):
        by_key[(len(ids), si)].append((idx, ids))

    captured: List[torch.Tensor] = []
    cur_si = [0]

    def _hook(_mod: Any, _inp: Any, output: Any) -> Any:
        h = output[0] if isinstance(output, tuple) else output
        captured.append(h[:, cur_si[0], :].float().cpu())
        return output

    out_arr: Optional[np.ndarray] = None
    handle = get_layer_module(model, layer_idx).register_forward_hook(_hook)
    try:
        for (_Lp, si), group in by_key.items():
            cur_si[0] = si
            for s in range(0, len(group), batch_size):
                chunk = group[s : s + batch_size]
                ids_t = torch.tensor([it[1] for it in chunk], dtype=torch.long, device=device)
                attn_t = torch.ones_like(ids_t)
                captured.clear()
                model(input_ids=ids_t, attention_mask=attn_t, use_cache=False)
                vecs = captured[0].numpy()
                if out_arr is None:
                    out_arr = np.empty((len(all_prompt_ids), vecs.shape[1]), dtype=np.float64)
                for row_i, (orig_idx, _) in enumerate(chunk):
                    out_arr[orig_idx] = vecs[row_i]
    finally:
        handle.remove()
    assert out_arr is not None
    return out_arr


@torch.no_grad()
def score_full_sequence_class_logprobs(
    model: Any,
    pad_id: int,
    prompt_ids_list: List[List[int]],
    subj_idxs_list: List[int],
    cls_tok_lists: List[List[int]],
    layer_idx: int,
    steer_vecs: Optional[np.ndarray],
) -> np.ndarray:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    C = len(cls_tok_lists)
    P = len(prompt_ids_list)

    max_lc = max(len(x) for x in cls_tok_lists)
    cls_ids_t = torch.full((C, max_lc), pad_id, dtype=torch.long, device=device)
    cls_lens = np.array([len(x) for x in cls_tok_lists], dtype=np.int64)
    for ci, ids in enumerate(cls_tok_lists):
        cls_ids_t[ci, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

    scores = np.empty((P, C), dtype=np.float64)
    layer_mod = get_layer_module(model, layer_idx)
    by_key: Dict[Tuple[int, int], List[Tuple[int, List[int]]]] = defaultdict(list)
    for p_idx, (pids, si) in enumerate(zip(prompt_ids_list, subj_idxs_list)):
        by_key[(len(pids), si)].append((p_idx, pids))

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 16.0
    vocab_sz = int(getattr(model.config, "vocab_size", 128000))
    if vram_gb >= 75.0:
        max_prompts_per_batch = 12 if vocab_sz <= 160000 else 8
    elif vram_gb >= 35.0:
        max_prompts_per_batch = 8 if vocab_sz <= 160000 else 6
    else:
        max_prompts_per_batch = 2

    for (Lp, si), group in by_key.items():
        for g0 in range(0, len(group), max_prompts_per_batch):
            chunk = group[g0 : g0 + max_prompts_per_batch]
            B = len(chunk)
            p_indices = [it[0] for it in chunk]
            full_ids = torch.full((B * C, Lp + max_lc), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((B * C, Lp + max_lc), dtype=torch.long, device=device)
            for bi, (_, pids) in enumerate(chunk):
                p_t = torch.tensor(pids, dtype=torch.long, device=device)
                row0, row1 = bi * C, (bi + 1) * C
                full_ids[row0:row1, :Lp] = p_t.unsqueeze(0)
                full_ids[row0:row1, Lp:] = cls_ids_t
                for ci in range(C):
                    attn_mask[row0 + ci, : Lp + int(cls_lens[ci])] = 1

            handle = None
            if steer_vecs is not None:
                sv_b = torch.tensor(steer_vecs[p_indices], dtype=dtype, device=device)
                sv_rep = sv_b.repeat_interleave(C, dim=0)

                def _steer_hook(_mod: Any, _inp: Any, output: Any, _si: int = si, _sv: torch.Tensor = sv_rep) -> Any:
                    if isinstance(output, tuple):
                        h = output[0].clone()
                        h[:, _si, :] = _sv
                        return (h,) + output[1:]
                    h = output.clone()
                    h[:, _si, :] = _sv
                    return h

                handle = layer_mod.register_forward_hook(_steer_hook)

            try:
                logits = model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False).logits
            finally:
                if handle is not None:
                    handle.remove()

            lp_slice = torch.log_softmax(logits[:, Lp - 1 : Lp - 1 + max_lc, :].float(), dim=-1)
            idx_rep = cls_ids_t.repeat(B, 1).unsqueeze(-1)
            tok_lp = torch.gather(lp_slice, dim=-1, index=idx_rep).squeeze(-1).cpu().numpy().reshape(B, C, max_lc)
            for bi, p_idx in enumerate(p_indices):
                for ci in range(C):
                    scores[p_idx, ci] = float(np.mean(tok_lp[bi, ci, : int(cls_lens[ci])]))

    return scores


def compute_metrics(
    score_mat: np.ndarray,
    target_y: np.ndarray,
    n_classes: int,
    base_y: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    P, _C = score_mat.shape
    margins = np.empty(P, dtype=np.float64)
    base_margins = np.empty(P, dtype=np.float64) if base_y is not None else None
    preds = np.argmax(score_mat, axis=1)
    top3 = np.argsort(score_mat, axis=1)[:, -3:]
    top3_hits = np.array([int(target_y[p]) in top3[p] for p in range(P)], dtype=np.float64)

    for p in range(P):
        yi = int(target_y[p])
        s_t = float(score_mat[p, yi])
        others = np.delete(score_mat[p], yi)
        m_o = float(np.max(others))
        margins[p] = s_t - (m_o + math.log(float(np.mean(np.exp(others - m_o)))))
        if base_y is not None and base_margins is not None:
            bi = int(base_y[p])
            s_b = float(score_mat[p, bi])
            ob = np.delete(score_mat[p], bi)
            mb = float(np.max(ob))
            base_margins[p] = s_b - (mb + math.log(float(np.mean(np.exp(ob - mb)))))

    recalls = [float((preds[target_y == c] == c).mean()) for c in range(n_classes) if np.any(target_y == c)]
    return {
        "margins": margins,
        "base_margins": base_margins,
        "preds": preds,
        "bal_acc": float(np.mean(recalls)) if recalls else 0.0,
        "micro_acc": float((preds == target_y).mean()),
        "top3_acc": float(top3_hits.mean()),
    }


def subset_bal_acc(preds: np.ndarray, target_y: np.ndarray, mask: np.ndarray, n_classes: int) -> float:
    if not np.any(mask):
        return 0.0
    p_sub, y_sub = preds[mask], target_y[mask]
    recalls = [float((p_sub[y_sub == c] == c).mean()) for c in range(n_classes) if np.any(y_sub == c)]
    return float(np.mean(recalls)) if recalls else 0.0


def twoway_cluster_bootstrap(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    donor_clusters: np.ndarray,
    base_clusters: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261128,
) -> Dict[str, Any]:
    """Exact two-way donor-cluster x base-cluster Bayesian bootstrap + sign-flip donor-cluster perm p."""
    d = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    obs = float(np.mean(d))
    _, d_inv = np.unique(donor_clusters, return_inverse=True)
    _, b_inv = np.unique(base_clusters, return_inverse=True)
    nd, nb = int(d_inv.max()) + 1, int(b_inv.max()) + 1
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        w = rng.exponential(1.0, size=nd)[d_inv] * rng.exponential(1.0, size=nb)[b_inv]
        boots[k] = float(np.sum(w * d) / np.sum(w))
    p_twoway = float((1 + np.sum(boots <= 0.0)) / (n_boot + 1))

    # Also donor-cluster sign-flip permutation p for strict continuity with v1.1
    uniq_d = np.unique(donor_clusters)
    diff_c = np.array([float(np.mean(d[donor_clusters == c])) for c in uniq_d], dtype=np.float64)
    w_c = np.array([float(np.sum(donor_clusters == c)) for c in uniq_d], dtype=np.float64)
    w_c /= w_c.sum()
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(uniq_d)))
    perms = (signs * (w_c[None, :] * diff_c[None, :])).sum(axis=1)
    p_signflip = float((1 + np.sum(perms >= obs)) / (n_boot + 1))

    return {
        "mean_a": round(float(np.mean(a_vals)), 5),
        "mean_b": round(float(np.mean(b_vals)), 5),
        "diff": round(obs, 5),
        "ci95_twoway": [round(float(np.quantile(boots, 0.025)), 5), round(float(np.quantile(boots, 0.975)), 5)],
        "p_one_sided_twoway": round(p_twoway, 6),
        "p_one_sided_signflip": round(p_signflip, 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-npz", default="/content/e7c_3d_v2_gpu_bundle.npz")
    ap.add_argument("--meta-json", default="/content/e7c_3d_v2_gpu_meta.json")
    ap.add_argument("--out-json", default="/content/results_e7c_3d_v2_gpu.json")
    ap.add_argument(
        "--recipients",
        nargs="+",
        default=["llama3_8b", "qwen25_7b", "gemma2_9b", "mistral_7b", "falcon3_7b"],
    )
    args, _ = ap.parse_known_args()

    t_all = time.time()
    eval_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    meta = json.loads(Path(args.meta_json).read_text())
    bundle = np.load(args.bundle_npz)
    actual_bundle_sha = hashlib.sha256(Path(args.bundle_npz).read_bytes()).hexdigest()
    assert actual_bundle_sha == meta["bundle_sha256"], "Bundle SHA-256 mismatch!"

    env_info = {
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
        "attn_implementation_policy": "eager for gemma2_9b (logit soft-capping), sdpa for llama3/qwen25/mistral/falcon3",
    }
    print("[Environment]", json.dumps(env_info), flush=True)

    items = meta["items"]
    classes = meta["classes"]
    atc3_names = meta["atc3_names"]
    C = len(classes)
    C3 = len(atc3_names)
    cls_to_id = {c: i for i, c in enumerate(classes)}
    template = meta["primary_template"]
    mech_template = meta["mech_template"]
    prompts = [it["primary_prompt"] for it in items]
    subjects = [it["subject"] for it in items]
    mech_prompts = [mech_template.format(s) for s in subjects]

    tr_idx = np.array(meta["train_idx"], dtype=np.int64)
    va_pairs = [tuple(p) for p in meta["val_pairs"]]
    va_null_donors = np.array(meta["val_cross_null_donors"], dtype=np.int64)
    te_pairs = [tuple(p) for p in meta["test_pairs"]]
    te_null_donors = np.array(meta["test_cross_null_donors"], dtype=np.int64)

    va_bases = [a for a, _ in va_pairs]
    va_donors = np.array([b for _, b in va_pairs], dtype=np.int64)
    va_target_y = np.array([cls_to_id[items[b]["object"]] for _, b in va_pairs], dtype=np.int64)

    te_bases = [a for a, _ in te_pairs]
    te_donors = np.array([b for _, b in te_pairs], dtype=np.int64)
    te_base_y = np.array([cls_to_id[items[a]["object"]] for a, _ in te_pairs], dtype=np.int64)
    te_target_y = np.array([cls_to_id[items[b]["object"]] for _, b in te_pairs], dtype=np.int64)
    te_base_clusters = np.array([items[a]["cluster_id"] for a, _ in te_pairs], dtype=np.int64)
    te_donor_clusters = np.array([items[b]["cluster_id"] for _, b in te_pairs], dtype=np.int64)
    te_sf_mask = np.array([not items[b]["has_inn_stem_v3"] for _, b in te_pairs], dtype=bool)

    # ATC-3 mechanism sub-class test indices (donors with clean ATC-3 label != base ATC-3)
    te_atc3_pos = [
        k for k, (a, b) in enumerate(te_pairs)
        if items[b]["atc3_id"] >= 0 and items[a]["atc3_id"] != items[b]["atc3_id"]
    ]
    te_atc3_y = np.array([items[te_pairs[k][1]]["atc3_id"] for k in te_atc3_pos], dtype=np.int64)
    te_atc3_d_cl = te_donor_clusters[te_atc3_pos]
    te_atc3_b_cl = te_base_clusters[te_atc3_pos]

    arm_keys = [
        "Z_FUSE_SCHUR_2D_x_R3D_v2_nys",
        "Z_FUSE_SCHUR_2D_x_R3D_v1_nys",
        "Z_FUSE_SCHUR_2D_x_P3D_2D_topo_nys",
        "Z_2D_only_nys",
        "Z_R3D_v2_full_nys",
        "Z_R3D_v1_plusQ_nys",
        "Z_SIZE_CHARGE_NULL_nys",
        "Z_FUSE_SCHUR_2D_x_R3D_v2_lohe96",
    ]
    atc3_arms = {"Z_FUSE_SCHUR_2D_x_R3D_v2_nys", "Z_2D_only_nys", "Z_R3D_v2_full_nys", "Z_SIZE_CHARGE_NULL_nys"}

    per_model: Dict[str, Any] = {}
    out_p = Path(args.out_json)
    if out_p.exists():
        try:
            prev = json.loads(out_p.read_text())
            if isinstance(prev, dict) and prev.get("bundle_sha256") == actual_bundle_sha and "per_model" in prev:
                per_model.update(prev["per_model"])
                print(f"[Resume] Loaded {len(per_model)} verified models: {list(per_model.keys())}", flush=True)
        except Exception as e:
            print(f"[Resume warn] {e}", flush=True)

    for m_key in args.recipients:
        if m_key in per_model:
            print(f"[Skip cached] {m_key}", flush=True)
            continue
        tm0 = time.time()
        repo_id, layer_idx = CORE_LLMS[m_key]
        print(f"\n================ [{m_key}] {repo_id} (L{layer_idx}, R3D v2 High-Rank Nystrom + PMI) ================", flush=True)
        tok = AutoTokenizer.from_pretrained(repo_id, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        pad_id = int(tok.pad_token_id)

        all_p_ids, all_s_idx = [], []
        all_m_ids, all_ms_idx = [], []
        for subj in subjects:
            pids, si = locate_subject_last_token(tok, template, subj)
            all_p_ids.append(pids); all_s_idx.append(si)
            mids, msi = locate_subject_last_token(tok, mech_template, subj)
            all_m_ids.append(mids); all_ms_idx.append(msi)
        n_not_penult = sum(1 for pids, si in zip(all_p_ids, all_s_idx) if si != len(pids) - 2)
        cls_tok_lists = tokenize_class_suffixes_joint(tok, prompts[:5], all_p_ids[:5], classes)
        atc3_tok_lists = tokenize_class_suffixes_joint(tok, mech_prompts[:5], all_m_ids[:5], atc3_names)

        attn_impl = "eager" if m_key == "gemma2_9b" else "sdpa"
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=torch.bfloat16, device_map="auto", attn_implementation=attn_impl
        ).eval()

        model_rev = resolve_hf_commit_sha(repo_id, model)
        tok_vocab_sha = hashlib.sha256(
            json.dumps(sorted(tok.get_vocab().items()), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        print(f"  [Provenance] commit={model_rev} | attn={attn_impl} | vocab={tok_vocab_sha[:16]} | non_penult={n_not_penult}", flush=True)

        H_all = extract_subject_last_token_hidden(model, all_p_ids, all_s_idx, layer_idx=layer_idx, batch_size=32)
        H_tr = H_all[tr_idx]
        H_mech_all = extract_subject_last_token_hidden(model, all_m_ids, all_ms_idx, layer_idx=layer_idx, batch_size=32)
        H_mech_tr = H_mech_all[tr_idx]

        va_base_pids = [all_p_ids[a] for a in va_bases]
        va_base_si = [all_s_idx[a] for a in va_bases]
        te_base_pids = [all_p_ids[a] for a in te_bases]
        te_base_si = [all_s_idx[a] for a in te_bases]
        te_mech_pids = [all_m_ids[te_bases[k]] for k in te_atc3_pos]
        te_mech_si = [all_ms_idx[te_bases[k]] for k in te_atc3_pos]

        # Sanity #1 strictly on 5 VAL pairs (Opus P2-6: never test pairs!)
        s_sham_5 = score_full_sequence_class_logprobs(model, pad_id, va_base_pids[:5], va_base_si[:5], cls_tok_lists, layer_idx, None)
        base5_h = np.stack([H_all[va_bases[k]] for k in range(5)], axis=0)
        s_self_5 = score_full_sequence_class_logprobs(model, pad_id, va_base_pids[:5], va_base_si[:5], cls_tok_lists, layer_idx, base5_h)
        hook_err = float(np.max(np.abs(s_sham_5 - s_self_5)))
        hook_mean_err = float(np.mean(np.abs(s_sham_5 - s_self_5)))
        assert hook_mean_err < 0.05 and hook_err < 0.25, f"Val hook sanity failed on {m_key}: mean={hook_mean_err}, max={hook_err}"
        print(f"  [Val Hook Sanity PASS] mean={hook_mean_err:.5f}, max={hook_err:.5f}", flush=True)

        # Val-only PMI baseline from unsteered val prompts (for SHAM/ORACLE reference)
        s_val_sham = score_full_sequence_class_logprobs(model, pad_id, va_base_pids, va_base_si, cls_tok_lists, layer_idx, None)
        b_cal_sham = s_val_sham.mean(axis=0, keepdims=True)  # (1, C)

        m_res: Dict[str, Any] = {
            "repo_id": repo_id,
            "layer": layer_idx,
            "attn_implementation": attn_impl,
            "commit_hash": model_rev,
            "tokenizer_full_vocab_sha256": tok_vocab_sha,
            "eval_script_sha256": eval_sha,
            "n_not_penult": n_not_penult,
            "val_hook_sanity_mean_err": round(hook_mean_err, 6),
            "val_hook_sanity_max_err": round(hook_err, 6),
            "arms": {},
            "atc3_arms": {},
        }

        def _pack(s_raw: np.ndarray, b_cal: np.ndarray, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            m_raw = compute_metrics(s_raw, te_target_y, C, base_y=te_base_y)
            m_pmi = compute_metrics(s_raw - b_cal, te_target_y, C, base_y=te_base_y)
            rec: Dict[str, Any] = {
                "raw_log_odds": round(float(m_raw["margins"].mean()), 5),
                "raw_bal_acc": round(m_raw["bal_acc"], 4),
                "raw_micro_acc": round(m_raw["micro_acc"], 4),
                "raw_top3_acc": round(m_raw["top3_acc"], 4),
                "pmi_log_odds": round(float(m_pmi["margins"].mean()), 5),
                "pmi_bal_acc": round(m_pmi["bal_acc"], 4),
                "pmi_micro_acc": round(m_pmi["micro_acc"], 4),
                "pmi_top3_acc": round(m_pmi["top3_acc"], 4),
                "pmi_stemfree_log_odds": round(float(m_pmi["margins"][te_sf_mask].mean()), 5),
                "pmi_stemfree_bal_acc": round(subset_bal_acc(m_pmi["preds"], te_target_y, te_sf_mask, C), 4),
                "raw_margins": m_raw["margins"].tolist(),
                "pmi_margins": m_pmi["margins"].tolist(),
                "pmi_preds": m_pmi["preds"].tolist(),
            }
            if extra:
                rec.update(extra)
            return rec

        # SHAM_ZERO, ORACLE_DONOR_HIDDEN, ORACLE_CLASS_CENTROID
        s_sham = score_full_sequence_class_logprobs(model, pad_id, te_base_pids, te_base_si, cls_tok_lists, layer_idx, None)
        m_res["arms"]["SHAM_ZERO"] = _pack(s_sham, b_cal_sham)

        mu_h = H_tr.mean(axis=0, keepdims=True)
        r_sh = float(np.mean(np.linalg.norm(H_tr - mu_h, axis=1)))
        ora_don_h = mu_h + r_sh * l2_norm(H_all[te_donors] - mu_h)
        s_orad = score_full_sequence_class_logprobs(model, pad_id, te_base_pids, te_base_si, cls_tok_lists, layer_idx, ora_don_h)
        m_res["arms"]["ORACLE_DONOR_HIDDEN"] = _pack(s_orad, b_cal_sham)

        by_c = defaultdict(list)
        for ti in tr_idx:
            by_c[cls_to_id[items[ti]["object"]]].append(H_all[ti])
        c_vecs = {c: np.mean(vs, axis=0) for c, vs in by_c.items()}
        ora_cls_h = mu_h + r_sh * l2_norm(np.stack([c_vecs[int(yi)] for yi in te_target_y]) - mu_h)
        s_orac = score_full_sequence_class_logprobs(model, pad_id, te_base_pids, te_base_si, cls_tok_lists, layer_idx, ora_cls_h)
        m_res["arms"]["ORACLE_CLASS_CENTROID"] = _pack(s_orac, b_cal_sham)
        ora_lift = m_res["arms"]["ORACLE_CLASS_CENTROID"]["raw_log_odds"] - m_res["arms"]["SHAM_ZERO"]["raw_log_odds"]
        assert ora_lift > 0.30, f"Positive control failed on {m_key}: {ora_lift}"
        print(
            f"  [{m_key}] SHAM raw={m_res['arms']['SHAM_ZERO']['raw_bal_acc']:.3f} pmi={m_res['arms']['SHAM_ZERO']['pmi_bal_acc']:.3f} | "
            f"ORACLE_CLS raw={m_res['arms']['ORACLE_CLASS_CENTROID']['raw_bal_acc']:.3f} pmi={m_res['arms']['ORACLE_CLASS_CENTROID']['pmi_bal_acc']:.3f} (lift={ora_lift:+.2f})",
            flush=True,
        )

        # ATC-3 Mechanism Oracle & Sham baseline
        s_m_sham = score_full_sequence_class_logprobs(model, pad_id, te_mech_pids, te_mech_si, atc3_tok_lists, layer_idx, None)
        m_m_sham = compute_metrics(s_m_sham, te_atc3_y, C3)
        m_res["atc3_arms"]["SHAM_ZERO"] = {
            "raw_log_odds": round(float(m_m_sham["margins"].mean()), 5),
            "raw_bal_acc": round(m_m_sham["bal_acc"], 4),
            "raw_margins": m_m_sham["margins"].tolist(),
        }
        mu_hm = H_mech_tr.mean(axis=0, keepdims=True)
        r_shm = float(np.mean(np.linalg.norm(H_mech_tr - mu_hm, axis=1)))
        by_c3 = defaultdict(list)
        for ti in tr_idx:
            if items[ti]["atc3_id"] >= 0:
                by_c3[items[ti]["atc3_id"]].append(H_mech_all[ti])
        c3_vecs = {c: np.mean(vs, axis=0) for c, vs in by_c3.items()}
        ora_c3_h = mu_hm + r_shm * l2_norm(np.stack([c3_vecs.get(int(yi), mu_hm[0]) for yi in te_atc3_y]) - mu_hm)
        s_m_ora = score_full_sequence_class_logprobs(model, pad_id, te_mech_pids, te_mech_si, atc3_tok_lists, layer_idx, ora_c3_h)
        m_m_ora = compute_metrics(s_m_ora, te_atc3_y, C3)
        m_res["atc3_arms"]["ORACLE_ATC3_CENTROID"] = {
            "raw_log_odds": round(float(m_m_ora["margins"].mean()), 5),
            "raw_bal_acc": round(m_m_ora["bal_acc"], 4),
            "raw_margins": m_m_ora["margins"].tolist(),
        }

        # Evaluate ALL Zero-NN arms + EXACT ON-MANIFOLD CROSS-CLASS DONOR-PERMUTATION NULL!
        for ak in arm_keys:
            Z = bundle[ak].astype(np.float64)
            d_grid = (32, 64, 96) if Z.shape[1] <= 96 else (32, 64, 128, 192, 256)
            best_D, best_val_lo = d_grid[0], -1e9
            val_curve: Dict[str, float] = {}
            for d_cand in d_grid:
                if d_cand > min(Z.shape[1], len(tr_idx) - 1):
                    continue
                mp_v = CenteredShellProcrustes(d_cand).fit(Z[tr_idx], H_tr)
                sv = score_full_sequence_class_logprobs(model, pad_id, va_base_pids, va_base_si, cls_tok_lists, layer_idx, mp_v.transform(Z[va_donors]))
                v_lo = float(compute_metrics(sv, va_target_y, C)["margins"].mean())
                val_curve[str(d_cand)] = round(v_lo, 5)
                if v_lo > best_val_lo:
                    best_val_lo, best_D = v_lo, d_cand

            mp = CenteredShellProcrustes(best_D).fit(Z[tr_idx], H_tr)
            # Val-only cross-class null calibration vector b_cal (ZERO test leakage!)
            s_va_null = score_full_sequence_class_logprobs(model, pad_id, va_base_pids, va_base_si, cls_tok_lists, layer_idx, mp.transform(Z[va_null_donors]))
            b_cal = s_va_null.mean(axis=0, keepdims=True)

            # Real test donor steering AND exact on-manifold cross-class donor-permutation null!
            s_te = score_full_sequence_class_logprobs(model, pad_id, te_base_pids, te_base_si, cls_tok_lists, layer_idx, mp.transform(Z[te_donors]))
            s_te_null = score_full_sequence_class_logprobs(model, pad_id, te_base_pids, te_base_si, cls_tok_lists, layer_idx, mp.transform(Z[te_null_donors]))

            m_res["arms"][ak] = _pack(s_te, b_cal, extra={"best_D_val": best_D, "val_log_odds": round(best_val_lo, 5), "val_curve": val_curve})
            m_res["arms"][f"{ak}__CROSS_NULL"] = _pack(s_te_null, b_cal)
            print(
                f"  [{m_key} | {ak:34s}] D*={best_D:3d} | raw_bal={m_res['arms'][ak]['raw_bal_acc']:.4f} "
                f"pmi_bal={m_res['arms'][ak]['pmi_bal_acc']:.4f} (null_pmi_bal={m_res['arms'][f'{ak}__CROSS_NULL']['pmi_bal_acc']:.4f}) "
                f"| pmi_lo={m_res['arms'][ak]['pmi_log_odds']:+.3f} vs null={m_res['arms'][f'{ak}__CROSS_NULL']['pmi_log_odds']:+.3f}",
                flush=True,
            )

            # Fine-grained ATC-3 Mechanism Sub-Class Readout
            if ak in atc3_arms:
                mp_m = CenteredShellProcrustes(best_D).fit(Z[tr_idx], H_mech_tr)
                va_m_pids = [all_m_ids[a] for a in va_bases]
                va_m_si = [all_ms_idx[a] for a in va_bases]
                s_va_m_null = score_full_sequence_class_logprobs(model, pad_id, va_m_pids, va_m_si, atc3_tok_lists, layer_idx, mp_m.transform(Z[va_null_donors]))
                b_cal_m = s_va_m_null.mean(axis=0, keepdims=True)
                te_atc3_dons = te_donors[te_atc3_pos]
                te_atc3_nulls = te_null_donors[te_atc3_pos]
                s_m_te = score_full_sequence_class_logprobs(model, pad_id, te_mech_pids, te_mech_si, atc3_tok_lists, layer_idx, mp_m.transform(Z[te_atc3_dons]))
                s_m_null = score_full_sequence_class_logprobs(model, pad_id, te_mech_pids, te_mech_si, atc3_tok_lists, layer_idx, mp_m.transform(Z[te_atc3_nulls]))
                mm_pmi = compute_metrics(s_m_te - b_cal_m, te_atc3_y, C3)
                mm_n_pmi = compute_metrics(s_m_null - b_cal_m, te_atc3_y, C3)
                m_res["atc3_arms"][ak] = {
                    "pmi_log_odds": round(float(mm_pmi["margins"].mean()), 5),
                    "pmi_bal_acc": round(mm_pmi["bal_acc"], 4),
                    "pmi_top3_acc": round(mm_pmi["top3_acc"], 4),
                    "null_pmi_log_odds": round(float(mm_n_pmi["margins"].mean()), 5),
                    "null_pmi_bal_acc": round(mm_n_pmi["bal_acc"], 4),
                    "pmi_margins": mm_pmi["margins"].tolist(),
                    "null_pmi_margins": mm_n_pmi["margins"].tolist(),
                }

        m_res["elapsed_s"] = round(time.time() - tm0, 1)
        per_model[m_key] = m_res
        tmp_p = out_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps({"partial": True, "bundle_sha256": actual_bundle_sha, "env": env_info, "per_model": per_model}, indent=2))
        tmp_p.replace(out_p)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # AGGREGATE 5-LLM POOLED & PER-MODEL CONTRASTS (TWO-WAY DONOR x BASE BOOTSTRAP!)
    # =========================================================================
    recips = list(args.recipients)
    all_arm_names = list(per_model[recips[0]]["arms"].keys())

    def _pool(ak: str, field: str = "pmi_margins") -> np.ndarray:
        return np.mean([np.array(per_model[m]["arms"][ak][field], dtype=np.float64) for m in recips], axis=0)

    def _per_model_twoway(arm_a: str, arm_b: str, field: str, seed_base: int) -> Dict[str, Any]:
        pm: Dict[str, Any] = {}
        for idx_m, m in enumerate(recips):
            am = np.array(per_model[m]["arms"][arm_a][field], dtype=np.float64)
            bm = np.array(per_model[m]["arms"][arm_b][field], dtype=np.float64)
            pm[m] = twoway_cluster_bootstrap(am, bm, te_donor_clusters, te_base_clusters, seed=seed_base + idx_m)
        m_order = sorted(recips, key=lambda m: pm[m]["p_one_sided_twoway"])
        rmax = 0.0
        for rank, m in enumerate(m_order):
            rmax = max(rmax, min(1.0, pm[m]["p_one_sided_twoway"] * (len(recips) - rank)))
            pm[m]["p_holm_5llm_twoway"] = round(rmax, 6)
        return pm

    # Primary V2-H8: Z_FUSE_SCHUR_2D_x_R3D_v2_nys vs its exact on-manifold CROSS_NULL (PMI log-odds!)
    prim_ak = "Z_FUSE_SCHUR_2D_x_R3D_v2_nys"
    prim_null = f"{prim_ak}__CROSS_NULL"
    v2_h8_per_model = _per_model_twoway(prim_ak, prim_null, "pmi_margins", seed_base=6000)
    v2_h8_pooled = twoway_cluster_bootstrap(_pool(prim_ak), _pool(prim_null), te_donor_clusters, te_base_clusters, seed=6100)
    v2_h8_sf = twoway_cluster_bootstrap(_pool(prim_ak)[te_sf_mask], _pool(prim_null)[te_sf_mask], te_donor_clusters[te_sf_mask], te_base_clusters[te_sf_mask], seed=6101)
    n_pos = sum(1 for m in recips if v2_h8_per_model[m]["diff"] > 0.0)
    n_holm = sum(1 for m in recips if v2_h8_per_model[m]["diff"] > 0.0 and v2_h8_per_model[m]["p_holm_5llm_twoway"] < 0.05)

    # Secondary contrasts (all two-way donor x base cluster bootstrap!)
    sec = {
        "FUSE_v2_vs_CROSS_NULL_RAW": twoway_cluster_bootstrap(_pool(prim_ak, "raw_margins"), _pool(prim_null, "raw_margins"), te_donor_clusters, te_base_clusters, seed=6201),
        "FUSE_v2_vs_2D_only_PMI": twoway_cluster_bootstrap(_pool(prim_ak), _pool("Z_2D_only_nys"), te_donor_clusters, te_base_clusters, seed=6202),
        "FUSE_v2_vs_FUSE_P3D_2D_topo_PMI": twoway_cluster_bootstrap(_pool(prim_ak), _pool("Z_FUSE_SCHUR_2D_x_P3D_2D_topo_nys"), te_donor_clusters, te_base_clusters, seed=6203),
        "FUSE_v2_vs_FUSE_v1_PMI": twoway_cluster_bootstrap(_pool(prim_ak), _pool("Z_FUSE_SCHUR_2D_x_R3D_v1_nys"), te_donor_clusters, te_base_clusters, seed=6204),
        "FUSE_v2_nys256_vs_lohe96_PMI": twoway_cluster_bootstrap(_pool(prim_ak), _pool("Z_FUSE_SCHUR_2D_x_R3D_v2_lohe96"), te_donor_clusters, te_base_clusters, seed=6205),
        "FUSE_v2_vs_SIZE_CHARGE_PMI": twoway_cluster_bootstrap(_pool(prim_ak), _pool("Z_SIZE_CHARGE_NULL_nys"), te_donor_clusters, te_base_clusters, seed=6206),
        "2D_only_vs_CROSS_NULL_PMI": twoway_cluster_bootstrap(_pool("Z_2D_only_nys"), _pool("Z_2D_only_nys__CROSS_NULL"), te_donor_clusters, te_base_clusters, seed=6207),
        "R3D_v2_vs_CROSS_NULL_PMI": twoway_cluster_bootstrap(_pool("Z_R3D_v2_full_nys"), _pool("Z_R3D_v2_full_nys__CROSS_NULL"), te_donor_clusters, te_base_clusters, seed=6208),
        "R3D_v2_vs_R3D_v1_PMI": twoway_cluster_bootstrap(_pool("Z_R3D_v2_full_nys"), _pool("Z_R3D_v1_plusQ_nys"), te_donor_clusters, te_base_clusters, seed=6209),
        "R3D_v2_vs_SIZE_CHARGE_PMI": twoway_cluster_bootstrap(_pool("Z_R3D_v2_full_nys"), _pool("Z_SIZE_CHARGE_NULL_nys"), te_donor_clusters, te_base_clusters, seed=6210),
        "SIZE_CHARGE_vs_CROSS_NULL_PMI": twoway_cluster_bootstrap(_pool("Z_SIZE_CHARGE_NULL_nys"), _pool("Z_SIZE_CHARGE_NULL_nys__CROSS_NULL"), te_donor_clusters, te_base_clusters, seed=6211),
        "ORACLE_CLASS_vs_SHAM_PMI": twoway_cluster_bootstrap(_pool("ORACLE_CLASS_CENTROID"), _pool("SHAM_ZERO"), te_donor_clusters, te_base_clusters, seed=6212),
    }

    # ATC-3 Mechanism pooled summary
    atc3_pooled: Dict[str, Any] = {}
    for ak in ("Z_FUSE_SCHUR_2D_x_R3D_v2_nys", "Z_2D_only_nys", "Z_R3D_v2_full_nys", "Z_SIZE_CHARGE_NULL_nys"):
        a_m = np.mean([np.array(per_model[m]["atc3_arms"][ak]["pmi_margins"]) for m in recips], axis=0)
        b_m = np.mean([np.array(per_model[m]["atc3_arms"][ak]["null_pmi_margins"]) for m in recips], axis=0)
        atc3_pooled[ak] = {
            "pmi_bal_acc": round(float(np.mean([per_model[m]["atc3_arms"][ak]["pmi_bal_acc"] for m in recips])), 4),
            "null_pmi_bal_acc": round(float(np.mean([per_model[m]["atc3_arms"][ak]["null_pmi_bal_acc"] for m in recips])), 4),
            "pmi_top3_acc": round(float(np.mean([per_model[m]["atc3_arms"][ak]["pmi_top3_acc"] for m in recips])), 4),
            "vs_cross_null": twoway_cluster_bootstrap(a_m, b_m, te_atc3_d_cl, te_atc3_b_cl, seed=6300),
        }

    final = {
        "version": "e7c_3d_v2_gpu_2.0.0",
        "data_attribution": meta["data_attribution"],
        "elapsed_s": round(time.time() - t_all, 1),
        "environment": env_info,
        "provenance": {
            "bundle_sha256": meta["bundle_sha256"],
            "cohort_sha256": meta["cohort_sha256"],
            "v2_features_and_kernels_sha256": meta["v2_features_and_kernels_sha256"],
            "prereg_v2_sha256": meta["prereg_v2_sha256"],
            "r3d_v2_physics_sha256": meta["r3d_v2_physics_sha256"],
            "prepare_script_sha256": meta["prepare_script_sha256"],
            "eval_script_sha256": eval_sha,
        },
        "n_test_pairs": len(te_pairs),
        "n_test_distinct_bases": meta["n_test_distinct_bases"],
        "n_test_stemfree_v3": int(te_sf_mask.sum()),
        "n_test_atc3_pairs": len(te_atc3_pos),
        "pooled_summary": {
            ak: {
                "raw_log_odds": round(float(_pool(ak, "raw_margins").mean()), 5),
                "pmi_log_odds": round(float(_pool(ak, "pmi_margins").mean()), 5),
                "raw_bal_acc": round(float(np.mean([per_model[m]["arms"][ak]["raw_bal_acc"] for m in recips])), 4),
                "pmi_bal_acc": round(float(np.mean([per_model[m]["arms"][ak]["pmi_bal_acc"] for m in recips])), 4),
                "pmi_micro_acc": round(float(np.mean([per_model[m]["arms"][ak]["pmi_micro_acc"] for m in recips])), 4),
                "pmi_top3_acc": round(float(np.mean([per_model[m]["arms"][ak]["pmi_top3_acc"] for m in recips])), 4),
                "pmi_sf_bal_acc": round(float(np.mean([per_model[m]["arms"][ak]["pmi_stemfree_bal_acc"] for m in recips])), 4),
            }
            for ak in all_arm_names
        },
        "V2_H8_FUSE_vs_CROSS_NULL_pooled": v2_h8_pooled,
        "V2_H8_FUSE_vs_CROSS_NULL_STEMFREE": v2_h8_sf,
        "V2_H8_per_model": v2_h8_per_model,
        "V2_H8_n_positive_sign": n_pos,
        "V2_H8_n_models_holm5_twoway_p05": n_holm,
        "V2_H8_PASS": bool(n_pos == len(recips) and n_holm >= 4 and v2_h8_pooled["ci95_twoway"][0] > 0.0),
        "secondary_pooled_twoway": sec,
        "atc3_mechanism_pooled": atc3_pooled,
        "atc3_oracle_bal": round(float(np.mean([per_model[m]["atc3_arms"]["ORACLE_ATC3_CENTROID"]["raw_bal_acc"] for m in recips])), 4),
        "atc3_sham_bal": round(float(np.mean([per_model[m]["atc3_arms"]["SHAM_ZERO"]["raw_bal_acc"] for m in recips])), 4),
        "per_model": per_model,
    }
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(final, indent=2) + "\n")
    tmp_p.replace(out_p)

    print("\n================ R3D v2 LIVE 5-LLM FINAL SUMMARY (PMI CALIBRATED + CROSS-CLASS NULL) ================", flush=True)
    for ak, row in final["pooled_summary"].items():
        if ak.endswith("__CROSS_NULL") and ak != prim_null:
            continue
        print(
            f"  {ak:44s} | raw_bal={row['raw_bal_acc']:.4f} | pmi_bal={row['pmi_bal_acc']:.4f} "
            f"| pmi_top3={row['pmi_top3_acc']:.4f} | sf_bal={row['pmi_sf_bal_acc']:.4f} | pmi_lo={row['pmi_log_odds']:+.4f}",
            flush=True,
        )
    print("\nV2-H8 (FUSE_SCHUR vs ON-MANIFOLD CROSS_NULL):", final["V2_H8_FUSE_vs_CROSS_NULL_pooled"], f"| pos={n_pos}/5 holm5={n_holm}/5 PASS={final['V2_H8_PASS']}", flush=True)
    print("ATC-3 Mechanism (29 classes):", json.dumps(atc3_pooled, indent=2), flush=True)
    for k, v in sec.items():
        print(f"  {k:34s}: diff={v['diff']:+.4f} CI2w={v['ci95_twoway']} p2w={v['p_one_sided_twoway']:.5f}", flush=True)


if __name__ == "__main__":
    main()

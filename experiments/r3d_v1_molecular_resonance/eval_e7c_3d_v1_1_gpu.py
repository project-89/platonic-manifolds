#!/usr/bin/env python3
"""
Bug-Fixed Live 5-LLM E7c-3D Causal Steering Harness (R3D v1.1 — Opus G6 Compliant)
==================================================================================
Fixes ALL engineering defects from the archived v1.0 run (`eval_e7c_3d_gpu.py`):
  1. CRITICAL TOKEN-POSITION BUG FIX:
     Extracts AND patches hidden states at `subject_last_token` (the final token of
     `{Drug}` inside `"The pharmacological class of {Drug} is"`, located cleanly via
     exact character-offset mapping `locate_subject_last_token`), NOT at `Lp - 1`
     (`" is"`). In v1.0, patching `" is"` at early-middle layers L6-L12 left `{Drug}`
     untouched so attention heads read the unperturbed base drug and collapsed even
     `ORACLE_CLASS_CENTROID` to 1.70% vs 1.57% sham!
  2. EXACT PROVEN E7c PROCRUSTES GEOMETRY:
     Uses raw centered PCA projections `(Z - mu_Z) @ V_Z` -> `(H - mu_H) @ V_H` with
     strictly rigid Orthogonal Procrustes `R in O(D*)` and exact projected centered-shell
     radius `r_proj = mean(||(H_tr - mu_H) @ V_H||)` (matching proven E7c
     `fit_procrustes_map(..., mode="centered_shell")`), tuning `D* in {16, 32, 64, 96}`
     strictly on held-out val clusters!
  3. SENTENCEPIECE DUMMY-SPACE FIX (P1-2):
     Jointly tokenizes `prompt + " " + class_text` via `tokenize_candidate_suffix` with
     exact prefix-preservation assertion so SentencePiece models (Mistral-7B, Gemma-2-9B)
     never suffer spurious bare-space token artifacts!
  4. EXACT PROVENANCE LOCKING (Opus G6):
     Resolves real HuggingFace model commit SHA via `HfApi().model_info(repo_id).sha`
     (with local snapshot fallback), hashes the FULL sorted tokenizer vocabulary, and
     carries `r3d_v1_1_physics_sha256`, `protonation_engine_v1_1_sha256`, `cohort_sha256`,
     `spectra_sha256`, `prereg_sha256`, and `bundle_sha256` into the output JSON!
  5. AUTOMATED TWO-STAGE INSTRUMENT VERIFICATION ON EVERY LLM:
     (a) Self-injection sanity: patching base's own `H[base_idx]` at `subj_idx` matches
         `SHAM_ZERO` (`mean_err < 0.05`, `max_err < 0.25`).
     (b) Positive-control sanity: `ORACLE_CLASS_CENTROID` MUST lift donor-class log-odds
         by `> +0.30` nats over `SHAM_ZERO` (proving the steering channel is live!).
  6. CLEAN DEDUPLICATED R3D v1.1 COHORT (`N=1,011`, `27` WHO ATC classes, `469` clusters,
     `max OOF ECFP4 < 0.40`) + FULL DIAGNOSTICS:
     Reports `SHAM_ZERO`, `ORACLE_DONOR_HIDDEN`, `ORACLE_CLASS_CENTROID`, all 12 Zero-NN
     arms (including `Z_2D_within_class_shuf` & `Z_R3D_within_class_shuf`), unsteered
     base/donor recall (`UNSTEERED_TEST_RECALL`), base-class suppression (`base_log_odds`),
     Top-1 Bal Acc, Micro Acc, Top-3 Recall, `STEMFREE_v3`, and recall-conditioned subset!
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
    """Resolve exact HuggingFace repo commit SHA (fixes Opus G6 'unknown' commit hash)."""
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


def locate_subject_last_token(
    tokenizer: Any,
    template: str,
    subject: str,
) -> Tuple[List[int], int]:
    """Template-exact subject last-token localization (matches proven E7c harness!)."""
    char_start = template.index("{}")
    prompt = template.format(subject)
    char_end = char_start + len(subject)
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
    input_ids: List[int] = list(enc["input_ids"])
    offsets: List[Tuple[int, int]] = list(enc["offset_mapping"])
    overlapping = [
        idx for idx, (s, e) in enumerate(offsets)
        if e > s and s < char_end and e > char_start
    ]
    if not overlapping:
        raise RuntimeError(f"No overlapping tokens for {subject!r} in {prompt!r} (offsets={offsets})")
    last_tok = overlapping[-1]
    assert last_tok < len(input_ids) - 1, (
        f"Subject ends at final token in {prompt!r} (last_tok={last_tok}, len={len(input_ids)})"
    )
    assert offsets[last_tok][1] <= char_end, (
        f"Subject last token merges past char_end ({offsets[last_tok]} > {char_end}) in {prompt!r}"
    )
    return input_ids, last_tok


def tokenize_class_suffixes_joint(
    tokenizer: Any,
    sample_prompts: List[str],
    sample_p_ids: List[List[int]],
    class_texts: List[str],
) -> List[List[int]]:
    """
    Jointly tokenize `prompt + " " + candidate` and assert exact prefix preservation
    across multiple diverse prompts (P1-2: eliminates SentencePiece dummy-space bugs!).
    """
    p0, ids0 = sample_prompts[0], sample_p_ids[0]
    p0_len = len(ids0)
    suffixes: List[List[int]] = []
    for ct in class_texts:
        cand = ct.replace("-", " ")
        full0 = list(tokenizer(p0 + " " + cand, add_special_tokens=True)["input_ids"])
        assert len(full0) > p0_len and full0[:p0_len] == ids0, (
            f"Prefix mismatch on joint tokenization for {p0!r} + {cand!r}: "
            f"p_ids[-3:]={ids0[-3:]}, full[:p_len][-3:]={full0[:p0_len][-3:]}"
        )
        suf = full0[p0_len:]
        # Verify identical suffix across 4 additional prompts (all end in " is")
        for pj, idsj in zip(sample_prompts[1:5], sample_p_ids[1:5]):
            fullj = list(tokenizer(pj + " " + cand, add_special_tokens=True)["input_ids"])
            assert fullj[: len(idsj)] == idsj and fullj[len(idsj) :] == suf, (
                f"Context-dependent suffix mismatch on {pj!r} + {cand!r}!"
            )
        suffixes.append(suf)
    return suffixes


class CenteredShellProcrustes:
    """
    Exact proven E7c Centered-Shell Orthogonal Procrustes R in O(D):
      - Fits top-D PCA bases V_Z, V_H on train-only centered clouds.
      - Solves exact orthogonal Procrustes R = argmin_{R in O(D)} ||(Zc V_Z) R - (Hc V_H)||_F.
      - Uses exact projected centered radius r_proj = mean(||(Hc V_H)_i||) matching E7c!
    """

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
        self.Vz = Vtz[:d].T  # (dz, d)
        self.Vh = Vth[:d].T  # (dh, d)
        Ap = Zc @ self.Vz
        Bp = Hc @ self.Vh
        self.r_proj = float(np.mean(np.linalg.norm(Bp, axis=1)))
        self.R, _ = orthogonal_procrustes(Ap, Bp)
        return self

    def transform(self, Z: np.ndarray) -> np.ndarray:
        assert self.R is not None and self.Vz is not None and self.Vh is not None
        mapped = ((Z - self.mz) @ self.Vz) @ self.R
        out_c = self.r_proj * l2_norm(mapped)
        return self.mh + out_c @ self.Vh.T


def get_layer_module(model: Any, layer_idx: int) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers[layer_idx]
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h[layer_idx]
    raise RuntimeError(f"Unsupported model architecture: {type(model)}")


@torch.no_grad()
def extract_subject_last_token_hidden(
    model: Any,
    all_prompt_ids: List[List[int]],
    all_subj_idxs: List[int],
    layer_idx: int,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Extract exact unpadded hidden states at `subject_last_token` (final token of {Drug})
    at transformer block `layer_idx` by grouping prompts of identical `(Lp, subj_idx)`
    (zero left-padding / RoPE mismatch!).
    """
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
    steer_vecs: Optional[np.ndarray],  # (P, d_model) or None for SHAM_ZERO
) -> np.ndarray:
    """
    EXACT full-sequence length-normalized log-probability score matrix (P, C):
      S[p, c] = (1 / L_c) * sum_{t=1}^{L_c} log P(tok_{c,t} | prompt[p], steer_vec[p]@subj_idx, tok_{c,<t})

    Patches `h[:, subj_idx, :] = sv_rep` (final token of `{Drug}`!), grouped by exact
    `(Lp, subj_idx)` so positions `0..Lp-1` have ZERO left-padding and identical RoPE!
    """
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
                sv_b = torch.tensor(steer_vecs[p_indices], dtype=dtype, device=device)  # (B, d_model)
                sv_rep = sv_b.repeat_interleave(C, dim=0)  # (B * C, d_model)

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

            # Token t of class continuation sits at Lp + t, predicted by logits at Lp - 1 + t
            lp_slice = torch.log_softmax(logits[:, Lp - 1 : Lp - 1 + max_lc, :].float(), dim=-1)
            idx_rep = cls_ids_t.repeat(B, 1).unsqueeze(-1)
            tok_lp = torch.gather(lp_slice, dim=-1, index=idx_rep).squeeze(-1).cpu().numpy()
            tok_lp = tok_lp.reshape(B, C, max_lc)
            for bi, p_idx in enumerate(p_indices):
                for ci in range(C):
                    lc = int(cls_lens[ci])
                    scores[p_idx, ci] = float(np.mean(tok_lp[bi, ci, :lc]))

    return scores


def compute_metrics(
    score_mat: np.ndarray,
    target_y: np.ndarray,
    n_classes: int,
    base_y: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Target-class log-odds margin per pair:
      margin[p] = L[p, y_p] - log(mean_{c != y_p} exp(L[p, c]))
    Plus Balanced Accuracy, Micro Accuracy, Top-3 Recall, and optional base-class log-odds!
    """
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
        lme = m_o + math.log(float(np.mean(np.exp(others - m_o))))
        margins[p] = s_t - lme

        if base_y is not None and base_margins is not None:
            bi = int(base_y[p])
            s_b = float(score_mat[p, bi])
            ob = np.delete(score_mat[p], bi)
            mb = float(np.max(ob))
            base_margins[p] = s_b - (mb + math.log(float(np.mean(np.exp(ob - mb)))))

    recalls = []
    for c in range(n_classes):
        m = target_y == c
        if np.any(m):
            recalls.append(float((preds[m] == c).mean()))
    bal_acc = float(np.mean(recalls)) if recalls else 0.0
    micro_acc = float((preds == target_y).mean())
    return {
        "margins": margins,
        "base_margins": base_margins,
        "preds": preds,
        "bal_acc": bal_acc,
        "micro_acc": micro_acc,
        "top3_acc": float(top3_hits.mean()),
    }


def subset_bal_acc(preds: np.ndarray, target_y: np.ndarray, mask: np.ndarray, n_classes: int) -> float:
    if not np.any(mask):
        return 0.0
    p_sub = preds[mask]
    y_sub = target_y[mask]
    recalls = [float((p_sub[y_sub == c] == c).mean()) for c in range(n_classes) if np.any(y_sub == c)]
    return float(np.mean(recalls)) if recalls else 0.0


def cluster_paired_bootstrap(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    donor_clusters: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261127,
) -> Dict[str, Any]:
    uniq_c = np.unique(donor_clusters)
    C = len(uniq_c)
    if C == 0:
        return {"mean_a": 0.0, "mean_b": 0.0, "diff": 0.0, "ci95": [0.0, 0.0], "p_one_sided": 1.0}
    diff_c = np.array([float(np.mean((a_vals - b_vals)[donor_clusters == c])) for c in uniq_c], dtype=np.float64)
    w_c = np.array([float(np.sum(donor_clusters == c)) for c in uniq_c], dtype=np.float64)
    w_c /= w_c.sum()
    obs = float(np.sum(w_c * diff_c))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, C, size=C)
        wb = w_c[idx]
        wb /= wb.sum()
        boots[b] = float(np.sum(wb * diff_c[idx]))
    signs = rng.choice([-1.0, 1.0], size=(n_boot, C))
    perms = (signs * (w_c[None, :] * diff_c[None, :])).sum(axis=1)
    p_one = float((1 + np.sum(perms >= obs)) / (n_boot + 1))
    return {
        "mean_a": round(float(a_vals.mean()), 5),
        "mean_b": round(float(b_vals.mean()), 5),
        "diff": round(obs, 5),
        "ci95": [round(float(np.quantile(boots, 0.025)), 5), round(float(np.quantile(boots, 0.975)), 5)],
        "p_one_sided": round(p_one, 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-npz", default="/content/e7c_3d_v1_1_gpu_bundle.npz")
    ap.add_argument("--meta-json", default="/content/e7c_3d_v1_1_gpu_meta.json")
    ap.add_argument("--out-json", default="/content/results_e7c_3d_v1_1_gpu.json")
    ap.add_argument(
        "--recipients",
        nargs="+",
        default=["llama3_8b", "qwen25_7b", "gemma2_9b", "mistral_7b", "falcon3_7b"],
    )
    args, _ = ap.parse_known_args()

    t_all = time.time()
    meta = json.loads(Path(args.meta_json).read_text())
    bundle = np.load(args.bundle_npz)
    actual_bundle_sha = hashlib.sha256(Path(args.bundle_npz).read_bytes()).hexdigest()
    assert actual_bundle_sha == meta["bundle_sha256"], "Bundle SHA-256 mismatch!"

    items = meta["items"]
    classes = meta["classes"]
    template = meta["primary_template"]
    cls_to_id = {c: i for i, c in enumerate(classes)}
    C = len(classes)
    prompts = [it["primary_prompt"] for it in items]
    subjects = [it["subject"] for it in items]

    tr_idx = np.array(meta["train_idx"], dtype=np.int64)
    te_idx = np.array(meta["test_idx"], dtype=np.int64)
    va_pairs = [tuple(p) for p in meta["val_pairs"]]
    te_pairs = [tuple(p) for p in meta["test_pairs"]]

    va_bases = [a for a, _ in va_pairs]
    va_donors = np.array([b for _, b in va_pairs], dtype=np.int64)
    va_target_y = np.array([cls_to_id[items[b]["object"]] for _, b in va_pairs], dtype=np.int64)

    te_bases = [a for a, _ in te_pairs]
    te_donors = np.array([b for _, b in te_pairs], dtype=np.int64)
    te_base_y = np.array([cls_to_id[items[a]["object"]] for a, _ in te_pairs], dtype=np.int64)
    te_target_y = np.array([cls_to_id[items[b]["object"]] for _, b in te_pairs], dtype=np.int64)
    te_donor_clusters = np.array([items[b]["cluster_id"] for _, b in te_pairs], dtype=np.int64)
    te_sf_mask = np.array([not items[b]["has_inn_stem_v3"] for _, b in te_pairs], dtype=bool)
    te_idx_y = np.array([cls_to_id[items[i]["object"]] for i in te_idx], dtype=np.int64)

    arm_keys = [
        "Z_COMB_2D_plus_R3D",
        "Z_COMB_2D_plus_R3D_plusQ",
        "Z_2D_only",
        "Z_R3D_v1_full",
        "Z_R3D_v1_plusQ",
        "Z_COMB_2D_plus_GEOM_v2b",
        "Z_COMB_2D_plus_f3",
        "Z_GEOM_v2b_only",
        "Z_SIZE_CHARGE_NULL",
        "Z_R3D_within_class_shuf",
        "Z_2D_within_class_shuf",
        "Z_NORM_MATCHED_RANDOM",
    ]

    per_model: Dict[str, Any] = {}
    out_p = Path(args.out_json)
    if out_p.exists():
        try:
            prev = json.loads(out_p.read_text())
            if isinstance(prev, dict) and prev.get("bundle_sha256") == actual_bundle_sha and "per_model" in prev:
                per_model.update(prev["per_model"])
                print(f"[Resume] Loaded {len(per_model)} verified models from {out_p}: {list(per_model.keys())}", flush=True)
        except Exception as e:
            print(f"[Resume warn] Could not load {out_p}: {e}", flush=True)

    for m_key in args.recipients:
        if m_key in per_model:
            print(f"[Skip cached] {m_key} already completed in {out_p}", flush=True)
            continue
        tm0 = time.time()
        repo_id, layer_idx = CORE_LLMS[m_key]
        print(f"\n================ [{m_key}] {repo_id} (layer L{layer_idx}, subject_last_token FIX!) ================", flush=True)
        tok = AutoTokenizer.from_pretrained(repo_id, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        pad_id = int(tok.pad_token_id)

        # Locate exact subject_last_token for ALL 1,011 prompts (assert 100% clean!)
        all_p_ids: List[List[int]] = []
        all_s_idx: List[int] = []
        for subj in subjects:
            pids, si = locate_subject_last_token(tok, template, subj)
            all_p_ids.append(pids)
            all_s_idx.append(si)
        n_not_penult = sum(1 for pids, si in zip(all_p_ids, all_s_idx) if si != len(pids) - 2)
        print(f"  [Locator PASS] 100% ({len(all_p_ids)}/{len(all_p_ids)}) subject_last_token localized (non-(Lp-2) count={n_not_penult})", flush=True)

        # Jointly tokenize all 27 class continuations with exact prefix assert!
        cls_tok_lists = tokenize_class_suffixes_joint(tok, prompts[:5], all_p_ids[:5], classes)
        print(f"  [Suffix Tokenizer PASS] 27 class suffixes verified (min_len={min(len(x) for x in cls_tok_lists)}, max_len={max(len(x) for x in cls_tok_lists)})", flush=True)

        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=torch.bfloat16, device_map="auto"
        ).eval()

        # Pin exact HF commit SHA & FULL sorted tokenizer vocabulary SHA-256 (Opus G6!)
        model_rev = resolve_hf_commit_sha(repo_id, model)
        tok_vocab_sha = hashlib.sha256(
            json.dumps(sorted(tok.get_vocab().items()), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        print(f"  [Provenance] commit={model_rev} | full_vocab_sha256={tok_vocab_sha[:16]}...", flush=True)

        # Extract canonical hidden states at `subject_last_token` on all 1,011 drugs!
        H_all = extract_subject_last_token_hidden(model, all_p_ids, all_s_idx, layer_idx=layer_idx, batch_size=32)
        H_tr = H_all[tr_idx]

        va_base_pids = [all_p_ids[a] for a in va_bases]
        va_base_si = [all_s_idx[a] for a in va_bases]
        te_base_pids = [all_p_ids[a] for a in te_bases]
        te_base_si = [all_s_idx[a] for a in te_bases]

        # Sanity Test #1: Self-injection at `subj_idx` MUST match SHAM_ZERO!
        s_sham_3 = score_full_sequence_class_logprobs(model, pad_id, te_base_pids[:3], te_base_si[:3], cls_tok_lists, layer_idx, None)
        base3_h = np.stack([H_all[te_bases[k]] for k in range(3)], axis=0)
        s_self_3 = score_full_sequence_class_logprobs(model, pad_id, te_base_pids[:3], te_base_si[:3], cls_tok_lists, layer_idx, base3_h)
        hook_err = float(np.max(np.abs(s_sham_3 - s_self_3)))
        hook_mean_err = float(np.mean(np.abs(s_sham_3 - s_self_3)))
        assert hook_mean_err < 0.05 and hook_err < 0.25, (
            f"Hook self-injection sanity failed on {m_key}: mean={hook_mean_err}, max={hook_err}"
        )
        print(f"  [Hook Sanity #1 PASS] self-inject@subj_idx: mean_err={hook_mean_err:.5f}, max_err={hook_err:.5f}", flush=True)

        # Unsteered LLM recall on all held-out test drugs (secondary diagnostic: which drugs does the LLM know?)
        s_unsteered_te = score_full_sequence_class_logprobs(
            model, pad_id, [all_p_ids[i] for i in te_idx], [all_s_idx[i] for i in te_idx], cls_tok_lists, layer_idx, None
        )
        met_unsteered = compute_metrics(s_unsteered_te, te_idx_y, C)
        recalled_item_top1 = {int(te_idx[k]): bool(met_unsteered["preds"][k] == te_idx_y[k]) for k in range(len(te_idx))}
        te_donor_rec_mask = np.array([recalled_item_top1[int(d)] for d in te_donors], dtype=bool)
        print(
            f"  [Unsteered Test Recall] log_odds={met_unsteered['margins'].mean():+.4f} "
            f"bal={met_unsteered['bal_acc']:.4f} micro={met_unsteered['micro_acc']:.4f} "
            f"top3={met_unsteered['top3_acc']:.4f} (n_top1_recalled={int(te_donor_rec_mask.sum())}/{len(te_donors)})",
            flush=True,
        )

        m_res: Dict[str, Any] = {
            "repo_id": repo_id,
            "layer": layer_idx,
            "commit_hash": model_rev,
            "tokenizer_full_vocab_sha256": tok_vocab_sha,
            "hook_sanity_mean_err": round(hook_mean_err, 6),
            "hook_sanity_max_err": round(hook_err, 6),
            "unsteered_test_drug_recall": {
                "mean_log_odds": round(float(met_unsteered["margins"].mean()), 5),
                "bal_acc": round(met_unsteered["bal_acc"], 4),
                "micro_acc": round(met_unsteered["micro_acc"], 4),
                "top3_acc": round(met_unsteered["top3_acc"], 4),
                "n_top1_recalled": int(te_donor_rec_mask.sum()),
                "donor_top1_recalled_mask": te_donor_rec_mask.tolist(),
            },
            "arms": {},
        }

        def _pack_arm(met: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            m_arr = met["margins"]
            bm_arr = met["base_margins"]
            rec: Dict[str, Any] = {
                "mean_log_odds": round(float(m_arr.mean()), 5),
                "bal_acc": round(met["bal_acc"], 4),
                "micro_acc": round(met["micro_acc"], 4),
                "top3_acc": round(met["top3_acc"], 4),
                "base_class_log_odds": round(float(bm_arr.mean()), 5) if bm_arr is not None else None,
                "stemfree_log_odds": round(float(m_arr[te_sf_mask].mean()), 5),
                "stemfree_bal_acc": round(subset_bal_acc(met["preds"], te_target_y, te_sf_mask, C), 4),
                "recalled_donor_log_odds": round(float(m_arr[te_donor_rec_mask].mean()), 5) if np.any(te_donor_rec_mask) else None,
                "recalled_donor_bal_acc": round(subset_bal_acc(met["preds"], te_target_y, te_donor_rec_mask, C), 4) if np.any(te_donor_rec_mask) else None,
                "margins": m_arr.tolist(),
                "preds": met["preds"].tolist(),
            }
            if extra:
                rec.update(extra)
            return rec

        # 1. SHAM_ZERO (unsteered base prompts scored against donor target class)
        s_sham = score_full_sequence_class_logprobs(model, pad_id, te_base_pids, te_base_si, cls_tok_lists, layer_idx, None)
        met_sham = compute_metrics(s_sham, te_target_y, C, base_y=te_base_y)
        m_res["arms"]["SHAM_ZERO"] = _pack_arm(met_sham)
        print(
            f"  [{m_key} | {'SHAM_ZERO':26s}] lo={met_sham['margins'].mean():+.4f} "
            f"base_lo={met_sham['base_margins'].mean():+.4f} bal={met_sham['bal_acc']:.4f} "
            f"mic={met_sham['micro_acc']:.4f} top3={met_sham['top3_acc']:.4f} sf_lo={met_sham['margins'][te_sf_mask].mean():+.4f}",
            flush=True,
        )

        # 2. ORACLE_DONOR_HIDDEN (donor drug's REAL hidden state at `subj_idx`, shell-normalized to train shell)
        mu_h = H_tr.mean(axis=0, keepdims=True)
        r_sh = float(np.mean(np.linalg.norm(H_tr - mu_h, axis=1)))
        ora_don_h = mu_h + r_sh * l2_norm(H_all[te_donors] - mu_h)
        s_orad = score_full_sequence_class_logprobs(model, pad_id, te_base_pids, te_base_si, cls_tok_lists, layer_idx, ora_don_h)
        met_orad = compute_metrics(s_orad, te_target_y, C, base_y=te_base_y)
        m_res["arms"]["ORACLE_DONOR_HIDDEN"] = _pack_arm(met_orad)
        print(
            f"  [{m_key} | {'ORACLE_DONOR_HIDDEN':26s}] lo={met_orad['margins'].mean():+.4f} "
            f"base_lo={met_orad['base_margins'].mean():+.4f} bal={met_orad['bal_acc']:.4f} "
            f"mic={met_orad['micro_acc']:.4f} top3={met_orad['top3_acc']:.4f} sf_lo={met_orad['margins'][te_sf_mask].mean():+.4f}",
            flush=True,
        )

        # 3. ORACLE_CLASS_CENTROID (train-fold language class centroids at `subj_idx`, shell-normalized)
        by_c = defaultdict(list)
        for ti in tr_idx:
            by_c[cls_to_id[items[ti]["object"]]].append(H_all[ti])
        c_vecs = {c: np.mean(vs, axis=0) for c, vs in by_c.items()}
        ora_cls_h = mu_h + r_sh * l2_norm(np.stack([c_vecs[int(yi)] for yi in te_target_y]) - mu_h)
        s_orac = score_full_sequence_class_logprobs(model, pad_id, te_base_pids, te_base_si, cls_tok_lists, layer_idx, ora_cls_h)
        met_orac = compute_metrics(s_orac, te_target_y, C, base_y=te_base_y)
        m_res["arms"]["ORACLE_CLASS_CENTROID"] = _pack_arm(met_orac)
        ora_lift = float(met_orac["margins"].mean() - met_sham["margins"].mean())
        print(
            f"  [{m_key} | {'ORACLE_CLASS_CENTROID':26s}] lo={met_orac['margins'].mean():+.4f} "
            f"(Δ={ora_lift:+.4f}) base_lo={met_orac['base_margins'].mean():+.4f} bal={met_orac['bal_acc']:.4f} "
            f"mic={met_orac['micro_acc']:.4f} top3={met_orac['top3_acc']:.4f} sf_lo={met_orac['margins'][te_sf_mask].mean():+.4f}",
            flush=True,
        )

        # Sanity Test #2: Positive-control instrument assertion (proves steering channel is LIVE!)
        assert ora_lift > 0.30, (
            f"Positive-control instrument FAILED on {m_key}: ORACLE_CLASS_CENTROID lift={ora_lift:+.4f} <= +0.30!"
        )
        print(f"  [Positive Control #2 PASS] ORACLE_CLASS_CENTROID lift = {ora_lift:+.4f} nats (> +0.30)!", flush=True)

        # 4. ALL 12 Zero-NN arms (D* in {16, 32, 64, 96} tuned strictly on held-out val clusters!)
        for ak in arm_keys:
            Z = bundle[ak].astype(np.float64)
            best_D, best_val_lo = 64, -1e9
            val_curve: Dict[str, float] = {}
            for d_cand in (16, 32, 64, 96):
                mp_v = CenteredShellProcrustes(d_cand).fit(Z[tr_idx], H_tr)
                hv = mp_v.transform(Z[va_donors])
                sv = score_full_sequence_class_logprobs(model, pad_id, va_base_pids, va_base_si, cls_tok_lists, layer_idx, hv)
                mv = compute_metrics(sv, va_target_y, C)["margins"]
                v_lo = float(mv.mean())
                val_curve[str(d_cand)] = round(v_lo, 5)
                if v_lo > best_val_lo:
                    best_val_lo, best_D = v_lo, d_cand

            mp = CenteredShellProcrustes(best_D).fit(Z[tr_idx], H_tr)
            h_te = mp.transform(Z[te_donors])
            s_te = score_full_sequence_class_logprobs(model, pad_id, te_base_pids, te_base_si, cls_tok_lists, layer_idx, h_te)
            met_te = compute_metrics(s_te, te_target_y, C, base_y=te_base_y)
            m_res["arms"][ak] = _pack_arm(met_te, extra={"best_D_val": best_D, "val_log_odds": round(best_val_lo, 5), "val_curve": val_curve})
            print(
                f"  [{m_key} | {ak:26s}] D*={best_D:2d} val={best_val_lo:+.4f} "
                f"lo={met_te['margins'].mean():+.4f} base_lo={met_te['base_margins'].mean():+.4f} "
                f"bal={met_te['bal_acc']:.4f} mic={met_te['micro_acc']:.4f} top3={met_te['top3_acc']:.4f} "
                f"sf_lo={met_te['margins'][te_sf_mask].mean():+.4f}",
                flush=True,
            )

        m_res["elapsed_s"] = round(time.time() - tm0, 1)
        per_model[m_key] = m_res
        # Atomic checkpoint after every model!
        tmp_p = out_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps({"partial": True, "bundle_sha256": actual_bundle_sha, "per_model": per_model}, indent=2))
        tmp_p.replace(out_p)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # AGGREGATE 5-LLM POOLED & PER-MODEL CONTRASTS FOR H8 v1.1 (Opus G6!)
    # =========================================================================
    recips = list(args.recipients)
    all_arm_names = list(per_model[recips[0]]["arms"].keys())
    controls_vs_comb = [
        "Z_2D_only",
        "Z_COMB_2D_plus_GEOM_v2b",
        "Z_COMB_2D_plus_f3",
        "Z_SIZE_CHARGE_NULL",
        "Z_R3D_within_class_shuf",
        "Z_2D_within_class_shuf",
        "Z_NORM_MATCHED_RANDOM",
        "SHAM_ZERO",
    ]
    pooled_arm_means = {
        ak: round(float(np.mean([per_model[m]["arms"][ak]["mean_log_odds"] for m in recips])), 5)
        for ak in all_arm_names
    }
    pooled_arm_bal = {
        ak: round(float(np.mean([per_model[m]["arms"][ak]["bal_acc"] for m in recips])), 4)
        for ak in all_arm_names
    }
    pooled_arm_micro = {
        ak: round(float(np.mean([per_model[m]["arms"][ak]["micro_acc"] for m in recips])), 4)
        for ak in all_arm_names
    }
    pooled_arm_top3 = {
        ak: round(float(np.mean([per_model[m]["arms"][ak]["top3_acc"] for m in recips])), 4)
        for ak in all_arm_names
    }
    pooled_arm_sf_lo = {
        ak: round(float(np.mean([per_model[m]["arms"][ak]["stemfree_log_odds"] for m in recips])), 5)
        for ak in all_arm_names
    }
    pooled_arm_sf_bal = {
        ak: round(float(np.mean([per_model[m]["arms"][ak]["stemfree_bal_acc"] for m in recips])), 4)
        for ak in all_arm_names
    }
    pooled_arm_base_lo = {
        ak: round(float(np.mean([per_model[m]["arms"][ak]["base_class_log_odds"] for m in recips])), 5)
        for ak in all_arm_names
    }
    best_ctrl = max(controls_vs_comb, key=lambda c: pooled_arm_means[c])

    def _per_model_contrast(arm_a: str, arm_b: str, seed_base: int) -> Dict[str, Any]:
        pm: Dict[str, Any] = {}
        for idx_m, m in enumerate(recips):
            am = np.array(per_model[m]["arms"][arm_a]["margins"], dtype=np.float64)
            bm = np.array(per_model[m]["arms"][arm_b]["margins"], dtype=np.float64)
            pm[m] = cluster_paired_bootstrap(am, bm, te_donor_clusters, seed=seed_base + idx_m)
        m_order = sorted(recips, key=lambda m: pm[m]["p_one_sided"])
        running_max = 0.0
        for rank, m in enumerate(m_order):
            p_adj = min(1.0, pm[m]["p_one_sided"] * (len(recips) - rank))
            running_max = max(running_max, p_adj)
            pm[m]["p_holm_5llm"] = round(running_max, 6)
        return pm

    per_model_h8 = _per_model_contrast("Z_COMB_2D_plus_R3D", best_ctrl, seed_base=3000)

    def _pool(ak: str) -> np.ndarray:
        return np.mean([np.array(per_model[m]["arms"][ak]["margins"], dtype=np.float64) for m in recips], axis=0)

    a_pool = _pool("Z_COMB_2D_plus_R3D")
    aq_pool = _pool("Z_COMB_2D_plus_R3D_plusQ")
    b_pool = _pool(best_ctrl)
    d2_pool = _pool("Z_2D_only")
    r3d_pool = _pool("Z_R3D_v1_full")
    r3dq_pool = _pool("Z_R3D_v1_plusQ")
    g2b_pool = _pool("Z_GEOM_v2b_only")
    cg2b_pool = _pool("Z_COMB_2D_plus_GEOM_v2b")
    cf3_pool = _pool("Z_COMB_2D_plus_f3")
    szq_pool = _pool("Z_SIZE_CHARGE_NULL")
    wc_r3d_pool = _pool("Z_R3D_within_class_shuf")
    wc_2d_pool = _pool("Z_2D_within_class_shuf")
    rand_pool = _pool("Z_NORM_MATCHED_RANDOM")
    sham_pool = _pool("SHAM_ZERO")
    orac_pool = _pool("ORACLE_CLASS_CENTROID")
    orad_pool = _pool("ORACLE_DONOR_HIDDEN")

    n_pos_sign = sum(1 for m in recips if per_model_h8[m]["diff"] > 0.0)
    n_sig_05 = sum(1 for m in recips if per_model_h8[m]["diff"] > 0.0 and per_model_h8[m]["p_one_sided"] < 0.05)
    n_sig_holm_5llm = sum(1 for m in recips if per_model_h8[m]["diff"] > 0.0 and per_model_h8[m]["p_holm_5llm"] < 0.05)

    final = {
        "version": "e7c_3d_v1_1_gpu_1.1.0",
        "data_attribution": meta["data_attribution"],
        "elapsed_s": round(time.time() - t_all, 1),
        "provenance": {
            "bundle_sha256": meta["bundle_sha256"],
            "cohort_sha256": meta["cohort_sha256"],
            "spectra_sha256": meta["spectra_sha256"],
            "prereg_sha256": meta["prereg_sha256"],
            "r3d_v1_1_physics_sha256": meta["r3d_v1_1_physics_sha256"],
            "protonation_engine_v1_1_sha256": meta["protonation_engine_v1_1_sha256"],
            "prepare_script_sha256": meta["prepare_script_sha256"],
            "eval_script_sha256": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
            "steering_site": "subject_last_token (exact char-offset final token of {Drug})",
            "procrustes_mode": "CenteredShellProcrustes (exact E7c raw-PCA projected-radius shell)",
            "suffix_tokenization": "joint prompt+candidate prefix-verified (SentencePiece dummy-space fixed)",
        },
        "n_molecules": meta["n_molecules"],
        "n_test_pairs": len(te_pairs),
        "n_test_stemfree_v3": int(te_sf_mask.sum()),
        "max_test_to_train_ecfp4": meta["max_test_to_train_ecfp4"],
        "pooled_arm_mean_log_odds": pooled_arm_means,
        "pooled_arm_mean_bal_acc": pooled_arm_bal,
        "pooled_arm_mean_micro_acc": pooled_arm_micro,
        "pooled_arm_mean_top3_acc": pooled_arm_top3,
        "pooled_arm_stemfree_log_odds": pooled_arm_sf_lo,
        "pooled_arm_stemfree_bal_acc": pooled_arm_sf_bal,
        "pooled_arm_base_class_log_odds": pooled_arm_base_lo,
        "best_control_vs_COMB": best_ctrl,
        "H8_COMB_vs_best_control_pooled": cluster_paired_bootstrap(a_pool, b_pool, te_donor_clusters, seed=4001),
        "H8_COMB_vs_best_control_STEMFREE": cluster_paired_bootstrap(a_pool[te_sf_mask], b_pool[te_sf_mask], te_donor_clusters[te_sf_mask], seed=4002),
        "H8_per_model_vs_best_control": per_model_h8,
        "H8_n_positive_sign": n_pos_sign,
        "H8_n_models_p05": n_sig_05,
        "H8_n_models_holm_5llm_p05": n_sig_holm_5llm,
        "H8_G6_acceptance_pass": bool(n_pos_sign == len(recips) and n_sig_holm_5llm >= 4),
        "secondary_pooled": {
            "ORACLE_CLASS_vs_SHAM": cluster_paired_bootstrap(orac_pool, sham_pool, te_donor_clusters, seed=4010),
            "ORACLE_DONOR_vs_SHAM": cluster_paired_bootstrap(orad_pool, sham_pool, te_donor_clusters, seed=4011),
            "COMB_vs_SHAM": cluster_paired_bootstrap(a_pool, sham_pool, te_donor_clusters, seed=4012),
            "COMB_vs_RANDOM": cluster_paired_bootstrap(a_pool, rand_pool, te_donor_clusters, seed=4013),
            "COMB_vs_SIZE_CHARGE": cluster_paired_bootstrap(a_pool, szq_pool, te_donor_clusters, seed=4014),
            "COMB_vs_2D_only": cluster_paired_bootstrap(a_pool, d2_pool, te_donor_clusters, seed=4015),
            "COMB_vs_COMB_GEOM_v2b": cluster_paired_bootstrap(a_pool, cg2b_pool, te_donor_clusters, seed=4016),
            "COMB_vs_COMB_f3": cluster_paired_bootstrap(a_pool, cf3_pool, te_donor_clusters, seed=4017),
            "COMB_plusQ_vs_best_control": cluster_paired_bootstrap(aq_pool, b_pool, te_donor_clusters, seed=4018),
            "2D_only_vs_SHAM": cluster_paired_bootstrap(d2_pool, sham_pool, te_donor_clusters, seed=4019),
            "2D_only_vs_RANDOM": cluster_paired_bootstrap(d2_pool, rand_pool, te_donor_clusters, seed=4020),
            "2D_only_vs_SIZE_CHARGE": cluster_paired_bootstrap(d2_pool, szq_pool, te_donor_clusters, seed=4021),
            "2D_only_vs_2D_wc_shuf": cluster_paired_bootstrap(d2_pool, wc_2d_pool, te_donor_clusters, seed=4022),
            "2D_only_vs_RANDOM_STEMFREE": cluster_paired_bootstrap(d2_pool[te_sf_mask], rand_pool[te_sf_mask], te_donor_clusters[te_sf_mask], seed=4023),
            "R3D_full_vs_SHAM": cluster_paired_bootstrap(r3d_pool, sham_pool, te_donor_clusters, seed=4024),
            "R3D_full_vs_RANDOM": cluster_paired_bootstrap(r3d_pool, rand_pool, te_donor_clusters, seed=4025),
            "R3D_full_vs_SIZE_CHARGE": cluster_paired_bootstrap(r3d_pool, szq_pool, te_donor_clusters, seed=4026),
            "R3D_full_vs_GEOM_v2b": cluster_paired_bootstrap(r3d_pool, g2b_pool, te_donor_clusters, seed=4027),
            "R3D_full_vs_R3D_wc_shuf": cluster_paired_bootstrap(r3d_pool, wc_r3d_pool, te_donor_clusters, seed=4028),
            "R3D_plusQ_vs_SHAM": cluster_paired_bootstrap(r3dq_pool, sham_pool, te_donor_clusters, seed=4029),
            "R3D_plusQ_vs_RANDOM": cluster_paired_bootstrap(r3dq_pool, rand_pool, te_donor_clusters, seed=4030),
            "R3D_plusQ_vs_SIZE_CHARGE": cluster_paired_bootstrap(r3dq_pool, szq_pool, te_donor_clusters, seed=4031),
            "R3D_plusQ_vs_GEOM_v2b": cluster_paired_bootstrap(r3dq_pool, g2b_pool, te_donor_clusters, seed=4032),
            "R3D_plusQ_vs_RANDOM_STEMFREE": cluster_paired_bootstrap(r3dq_pool[te_sf_mask], rand_pool[te_sf_mask], te_donor_clusters[te_sf_mask], seed=4033),
            "R3D_plusQ_vs_SIZE_CHARGE_STEMFREE": cluster_paired_bootstrap(r3dq_pool[te_sf_mask], szq_pool[te_sf_mask], te_donor_clusters[te_sf_mask], seed=4034),
            "COMB_vs_RANDOM_STEMFREE": cluster_paired_bootstrap(a_pool[te_sf_mask], rand_pool[te_sf_mask], te_donor_clusters[te_sf_mask], seed=4035),
        },
        "secondary_per_model": {
            "COMB_vs_RANDOM": _per_model_contrast("Z_COMB_2D_plus_R3D", "Z_NORM_MATCHED_RANDOM", seed_base=5000),
            "2D_only_vs_RANDOM": _per_model_contrast("Z_2D_only", "Z_NORM_MATCHED_RANDOM", seed_base=5100),
            "R3D_plusQ_vs_RANDOM": _per_model_contrast("Z_R3D_v1_plusQ", "Z_NORM_MATCHED_RANDOM", seed_base=5200),
            "R3D_plusQ_vs_SIZE_CHARGE": _per_model_contrast("Z_R3D_v1_plusQ", "Z_SIZE_CHARGE_NULL", seed_base=5300),
            "COMB_vs_2D_only": _per_model_contrast("Z_COMB_2D_plus_R3D", "Z_2D_only", seed_base=5400),
        },
        "per_model": per_model,
    }
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(final, indent=2) + "\n")
    tmp_p.replace(out_p)

    print("\n================ E7c-3D v1.1 LIVE 5-LLM FINAL SUMMARY ================", flush=True)
    for ak in all_arm_names:
        print(
            f"  {ak:26s} | lo={pooled_arm_means[ak]:+.4f} | bal={pooled_arm_bal[ak]:.4f} "
            f"| mic={pooled_arm_micro[ak]:.4f} | top3={pooled_arm_top3[ak]:.4f} "
            f"| sf_lo={pooled_arm_sf_lo[ak]:+.4f} | base_lo={pooled_arm_base_lo[ak]:+.4f}",
            flush=True,
        )
    print(f"\nBest control vs COMB_2D_plus_R3D: {best_ctrl}", flush=True)
    print("H8 pooled (COMB vs best ctrl):", final["H8_COMB_vs_best_control_pooled"], flush=True)
    print("H8 STEMFREE:", final["H8_COMB_vs_best_control_STEMFREE"], flush=True)
    print(f"H8 per-model: pos={n_pos_sign}/5 | p<0.05={n_sig_05}/5 | holm5<0.05={n_sig_holm_5llm}/5 | G6_PASS={final['H8_G6_acceptance_pass']}", flush=True)
    for k in ("ORACLE_CLASS_vs_SHAM", "ORACLE_DONOR_vs_SHAM", "COMB_vs_RANDOM", "2D_only_vs_RANDOM", "R3D_plusQ_vs_RANDOM", "R3D_plusQ_vs_SIZE_CHARGE", "COMB_vs_2D_only"):
        print(f"  {k:28s}: {final['secondary_pooled'][k]}", flush=True)


if __name__ == "__main__":
    main()

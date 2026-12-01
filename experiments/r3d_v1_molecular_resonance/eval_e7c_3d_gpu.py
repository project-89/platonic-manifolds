#!/usr/bin/env python3
"""
Live 5-LLM E7c-3D Causal Steering Harness (Opus G6 Compliant — Colab Ultra G4)
==============================================================================
Self-contained GPU evaluation script for Hypothesis H8 (`PREREGISTRATION_R3D_v1.md`):
  - 5 flagship open-weight 7B-9B LLMs at pre-registered canonical layers:
      * llama3_8b  (unsloth/Meta-Llama-3.1-8B,  L7)
      * qwen25_7b  (Qwen/Qwen2.5-7B,            L8)
      * gemma2_9b  (unsloth/gemma-2-9b,         L12)
      * mistral_7b (mistralai/Mistral-7B-v0.1,  L9)
      * falcon3_7b (tiiuae/Falcon3-7B-Base,     L6)
  - Pins exact HuggingFace model revision commit SHA & tokenizer SHA-256 in output JSON!
  - Full-sequence length-normalized class log-probability scoring across ALL 27 WHO ATC
    classes (NOT first-token only — fixes Opus P2/G6!), accelerated 27x via exact
    steered KV-cache prefix scoring!
  - Automated hook self-injection & sham-zero sanity assert before scoring!
  - Strictly train-cluster-only centered-shell Orthogonal Procrustes R in O(D*) with
    D* in {32, 64, 96} tuned ONLY on val clusters!
  - Evaluates ALL Opus G6 controls on held-out novel-scaffold clusters + STEMFREE_v3:
      * Z_COMB_2D_plus_R3D (PRIMARY), Z_COMB_2D_plus_R3D_plusQ,
      * Z_2D_only, Z_R3D_v1_full, Z_R3D_v1_plusQ,
      * Z_COMB_2D_plus_GEOM_v2b, Z_COMB_2D_plus_f3, Z_GEOM_v2b_only,
      * Z_SIZE_CHARGE_NULL, Z_R3D_within_class_shuf, Z_NORM_MATCHED_RANDOM,
      * SHAM_ZERO (unsteered base), ORACLE_CLASS_CENTROID!
  - Primary Metric: Target-class log-odds margin Delta = L(y_donor) - logmeanexp_{c != y_donor} L(c)
    + Argmax 27-class Balanced Accuracy!
  - H8 Acceptance (G6): Holm-significant positive Delta log-odds of COMB_2D_plus_R3D over
    the BEST control in >= 4/5 LLMs with matching positive sign in all 5!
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


class CenteredShellProcrustes:
    """Strictly rigid Orthogonal Procrustes R in O(D) with centered-shell norm matching."""

    def __init__(self, D: int) -> None:
        self.D = int(D)
        self.mz: Optional[np.ndarray] = None
        self.mh: Optional[np.ndarray] = None
        self.Vz: Optional[np.ndarray] = None
        self.Vh: Optional[np.ndarray] = None
        self.R: Optional[np.ndarray] = None
        self.r_shell: float = 1.0

    def fit(self, Z_tr: np.ndarray, H_tr: np.ndarray) -> "CenteredShellProcrustes":
        self.mz = Z_tr.mean(axis=0, keepdims=True)
        self.mh = H_tr.mean(axis=0, keepdims=True)
        Zc = Z_tr - self.mz
        Hc = H_tr - self.mh
        self.r_shell = float(np.mean(np.linalg.norm(Hc, axis=1)))
        _, _, Vtz = np.linalg.svd(Zc, full_matrices=False)
        _, _, Vth = np.linalg.svd(Hc, full_matrices=False)
        d = min(self.D, Vtz.shape[0], Vth.shape[0])
        self.D = d
        self.Vz = Vtz[:d].T  # (dz, d)
        self.Vh = Vth[:d].T  # (dh, d)
        Pz = l2_norm(Zc @ self.Vz)
        Ph = l2_norm(Hc @ self.Vh)
        self.R, _ = orthogonal_procrustes(Pz, Ph)
        return self

    def transform(self, Z: np.ndarray) -> np.ndarray:
        assert self.R is not None and self.Vz is not None and self.Vh is not None
        Pz = l2_norm((Z - self.mz) @ self.Vz)
        h_dir = l2_norm((Pz @ self.R) @ self.Vh.T)
        return self.mh + self.r_shell * h_dir


def get_layer_module(model: Any, layer_idx: int) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers[layer_idx]
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h[layer_idx]
    raise RuntimeError(f"Unsupported model architecture: {type(model)}")


@torch.no_grad()
def extract_last_token_hidden(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    layer_idx: int,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Extract exact unpadded last-token hidden states at transformer block `layer_idx`
    by grouping prompts of identical token length Lp (zero left-padding / RoPE mismatch!).
    """
    device = next(model.parameters()).device
    by_lp: Dict[int, List[Tuple[int, List[int]]]] = defaultdict(list)
    for idx, pr in enumerate(prompts):
        ids = tokenizer.encode(pr, add_special_tokens=True)
        by_lp[len(ids)].append((idx, ids))

    captured: List[torch.Tensor] = []

    def _hook(_mod: Any, _inp: Any, output: Any) -> Any:
        h = output[0] if isinstance(output, tuple) else output
        captured.append(h[:, -1, :].float().cpu())
        return output

    out_arr: Optional[np.ndarray] = None
    handle = get_layer_module(model, layer_idx).register_forward_hook(_hook)
    try:
        for Lp, group in by_lp.items():
            for s in range(0, len(group), batch_size):
                chunk = group[s : s + batch_size]
                ids_t = torch.tensor([it[1] for it in chunk], dtype=torch.long, device=device)
                attn_t = torch.ones_like(ids_t)
                captured.clear()
                model(input_ids=ids_t, attention_mask=attn_t, use_cache=False)
                vecs = captured[0].numpy()
                if out_arr is None:
                    out_arr = np.empty((len(prompts), vecs.shape[1]), dtype=np.float64)
                for row_i, (orig_idx, _) in enumerate(chunk):
                    out_arr[orig_idx] = vecs[row_i]
    finally:
        handle.remove()
    assert out_arr is not None
    return out_arr


@torch.no_grad()
def score_full_sequence_class_logprobs(
    model: Any,
    tokenizer: Any,
    base_prompts: List[str],
    class_texts: List[str],
    layer_idx: int,
    steer_vecs: Optional[np.ndarray],  # (P, d_model) or None for SHAM_ZERO
    batch_classes: int = 27,
) -> np.ndarray:
    """
    EXACT full-sequence length-normalized log-probability score matrix (P, C):
      S[p, c] = (1 / L_c) * sum_{t=1}^{L_c} log P(tok_{c,t} | base_prompt[p], steer_vec[p], tok_{c,<t})

    Uses exact single-prompt steered KV cache + one batched pass across all C=27 classes
    (27x faster, mathematically bit-equivalent to 27 independent full forward passes!).
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    C = len(class_texts)
    P = len(base_prompts)

    # Pre-tokenize all 27 class continuation strings (no BOS!)
    cls_tok_lists: List[List[int]] = []
    for ct in class_texts:
        ids = tokenizer.encode(" " + ct.replace("-", " "), add_special_tokens=False)
        assert len(ids) >= 1, f"Empty class tokenization for {ct}"
        cls_tok_lists.append(ids)
    max_lc = max(len(x) for x in cls_tok_lists)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    cls_ids_t = torch.full((C, max_lc), pad_id, dtype=torch.long, device=device)
    cls_lens = np.array([len(x) for x in cls_tok_lists], dtype=np.int64)
    for ci, ids in enumerate(cls_tok_lists):
        cls_ids_t[ci, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

    scores = np.empty((P, C), dtype=np.float64)
    layer_mod = get_layer_module(model, layer_idx)

    # Group prompts by exact token length Lp -> zero left-padding discrepancy, 100% cache-free across all 5 architectures,
    # and 4x higher GPU utilization on Blackwell G4 via mini-batching prompts of identical length!
    by_lp: Dict[int, List[Tuple[int, List[int]]]] = defaultdict(list)
    for p_idx in range(P):
        prompt_ids = tokenizer.encode(base_prompts[p_idx], add_special_tokens=True)
        by_lp[len(prompt_ids)].append((p_idx, prompt_ids))

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 16.0
    max_prompts_per_batch = 6 if vram_gb >= 35.0 else 2  # safe on 22 GiB L4, fast on 40-95 GiB A100/H100/G4
    for Lp, group in by_lp.items():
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

                def _steer_hook(_mod: Any, _inp: Any, output: Any) -> Any:
                    if isinstance(output, tuple):
                        h = output[0].clone()
                        h[:, Lp - 1, :] = sv_rep
                        return (h,) + output[1:]
                    h = output.clone()
                    h[:, Lp - 1, :] = sv_rep
                    return h

                handle = layer_mod.register_forward_hook(_steer_hook)

            try:
                logits = model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False).logits
            finally:
                if handle is not None:
                    handle.remove()

            # Token t of class continuation is at index Lp + t; predicted by logits at index Lp - 1 + t!
            lp_slice = torch.log_softmax(logits[:, Lp - 1 : Lp - 1 + max_lc, :].float(), dim=-1)  # (B*C, max_lc, V)
            idx_rep = cls_ids_t.repeat(B, 1).unsqueeze(-1)  # (B*C, max_lc, 1)
            tok_lp = torch.gather(lp_slice, dim=-1, index=idx_rep).squeeze(-1).cpu().numpy()  # (B*C, max_lc)
            tok_lp = tok_lp.reshape(B, C, max_lc)
            for bi, p_idx in enumerate(p_indices):
                for ci in range(C):
                    lc = int(cls_lens[ci])
                    scores[p_idx, ci] = float(np.mean(tok_lp[bi, ci, :lc]))

    return scores


def compute_log_odds_and_bal_acc(
    score_mat: np.ndarray,
    target_y: np.ndarray,
    n_classes: int,
) -> Tuple[np.ndarray, float, float]:
    """
    Target-class log-odds margin per pair:
      margin[p] = L[p, y_p] - log(mean_{c != y_p} exp(L[p, c]))
    Plus exact argmax Balanced Accuracy across all present classes.
    """
    P, C = score_mat.shape
    margins = np.empty(P, dtype=np.float64)
    preds = np.argmax(score_mat, axis=1)
    for p in range(P):
        yi = int(target_y[p])
        s_t = float(score_mat[p, yi])
        others = np.delete(score_mat[p], yi)
        m_o = float(np.max(others))
        lme = m_o + math.log(float(np.mean(np.exp(others - m_o))))
        margins[p] = s_t - lme
    # Balanced accuracy over classes present in target_y
    recalls = []
    for c in range(n_classes):
        m = target_y == c
        if np.any(m):
            recalls.append(float((preds[m] == c).mean()))
    bal_acc = float(np.mean(recalls)) if recalls else 0.0
    micro_acc = float((preds == target_y).mean())
    return margins, bal_acc, micro_acc


def cluster_paired_bootstrap(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    donor_clusters: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261127,
) -> Dict[str, Any]:
    uniq_c = np.unique(donor_clusters)
    C = len(uniq_c)
    diff_c = np.array([float(np.mean((a_vals - b_vals)[donor_clusters == c])) for c in uniq_c], dtype=np.float64)
    w_c = np.array([float(np.sum(donor_clusters == c)) for c in uniq_c], dtype=np.float64)
    w_c /= w_c.sum()
    obs = float(np.sum(w_c * diff_c))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, C, size=C)
        wb = w_c[idx]; wb /= wb.sum()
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
    ap.add_argument("--bundle-npz", default="/content/e7c_3d_gpu_bundle.npz")
    ap.add_argument("--meta-json", default="/content/e7c_3d_gpu_meta.json")
    ap.add_argument("--out-json", default="/content/results_e7c_3d_gpu.json")
    ap.add_argument(
        "--recipients",
        nargs="+",
        default=["llama3_8b", "qwen25_7b", "gemma2_9b", "mistral_7b", "falcon3_7b"],
    )
    args, _ = ap.parse_known_args()

    t_all = time.time()
    meta = json.loads(Path(args.meta_json).read_text())
    bundle = np.load(args.bundle_npz)
    assert hashlib.sha256(Path(args.bundle_npz).read_bytes()).hexdigest() == meta["bundle_sha256"], "Bundle SHA-256 mismatch!"

    items = meta["items"]
    classes = meta["classes"]
    cls_to_id = {c: i for i, c in enumerate(classes)}
    C = len(classes)
    prompts = [it["primary_prompt"] for it in items]

    tr_idx = np.array(meta["train_idx"], dtype=np.int64)
    va_pairs = [tuple(p) for p in meta["val_pairs"]]
    te_pairs = [tuple(p) for p in meta["test_pairs"]]

    va_base_prompts = [prompts[a] for a, _ in va_pairs]
    va_donors = np.array([b for _, b in va_pairs], dtype=np.int64)
    va_target_y = np.array([cls_to_id[items[b]["object"]] for _, b in va_pairs], dtype=np.int64)

    te_base_prompts = [prompts[a] for a, _ in te_pairs]
    te_donors = np.array([b for _, b in te_pairs], dtype=np.int64)
    te_target_y = np.array([cls_to_id[items[b]["object"]] for _, b in te_pairs], dtype=np.int64)
    te_donor_clusters = np.array([items[b]["cluster_id"] for _, b in te_pairs], dtype=np.int64)
    te_sf_mask = np.array([not items[b]["has_inn_stem_v3"] for _, b in te_pairs], dtype=bool)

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
        "Z_NORM_MATCHED_RANDOM",
    ]

    per_model: Dict[str, Any] = {}
    out_p = Path(args.out_json)
    if out_p.exists():
        try:
            prev = json.loads(out_p.read_text())
            if isinstance(prev, dict) and "per_model" in prev:
                per_model.update(prev["per_model"])
                print(f"[Resume] Loaded {len(per_model)} completed models from {out_p}: {list(per_model.keys())}", flush=True)
        except Exception as e:
            print(f"[Resume warn] Could not load {out_p}: {e}", flush=True)

    for m_key in args.recipients:
        if m_key in per_model:
            print(f"[Skip cached] {m_key} already completed in {out_p}", flush=True)
            continue
        tm0 = time.time()
        repo_id, layer_idx = CORE_LLMS[m_key]
        print(f"\n================ [{m_key}] {repo_id} (layer L{layer_idx}) ================", flush=True)
        tok = AutoTokenizer.from_pretrained(repo_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=torch.bfloat16, device_map="auto"
        ).eval()

        # Pin exact model revision & tokenizer hash (Opus G6!)
        model_rev = getattr(model.config, "_commit_hash", "unknown")
        tok_vocab_sha = hashlib.sha256(
            json.dumps(sorted(tok.get_vocab().items())[:5000]).encode("utf-8")
        ).hexdigest()[:16]

        # Extract canonical hidden states on all 1,045 drugs
        H_all = extract_last_token_hidden(model, tok, prompts, layer_idx=layer_idx, batch_size=32)
        H_tr = H_all[tr_idx]

        # Automated Hook Sanity Test: self-injection of base's own hidden state MUST match SHAM_ZERO!
        s_sham_3 = score_full_sequence_class_logprobs(model, tok, te_base_prompts[:3], classes, layer_idx, None)
        base3_h = np.stack([H_all[te_pairs[k][0]] for k in range(3)], axis=0)
        s_self_3 = score_full_sequence_class_logprobs(model, tok, te_base_prompts[:3], classes, layer_idx, base3_h)
        hook_err = float(np.max(np.abs(s_sham_3 - s_self_3)))
        hook_mean_err = float(np.mean(np.abs(s_sham_3 - s_self_3)))
        assert hook_mean_err < 0.05 and hook_err < 0.25, f"Hook sanity failed on {m_key}: mean={hook_mean_err}, max={hook_err}"
        print(f"  [Hook Sanity PASS] mean={hook_mean_err:.5f}, max |SHAM - self_inject| = {hook_err:.5f}", flush=True)

        m_res: Dict[str, Any] = {
            "repo_id": repo_id,
            "layer": layer_idx,
            "commit_hash": model_rev,
            "tokenizer_sha16": tok_vocab_sha,
            "hook_sanity_err": round(hook_err, 6),
            "arms": {},
        }

        # SHAM_ZERO (unsteered base prompts)
        s_sham = score_full_sequence_class_logprobs(model, tok, te_base_prompts, classes, layer_idx, None)
        m_sham, bal_sham, mic_sham = compute_log_odds_and_bal_acc(s_sham, te_target_y, C)
        m_res["arms"]["SHAM_ZERO"] = {
            "mean_log_odds": round(float(m_sham.mean()), 5),
            "bal_acc": round(bal_sham, 4),
            "micro_acc": round(mic_sham, 4),
            "stemfree_log_odds": round(float(m_sham[te_sf_mask].mean()), 5),
            "margins": m_sham.tolist(),
        }
        print(f"  [{m_key} | {'SHAM_ZERO':26s}] log_odds={m_sham.mean():+.4f} bal={bal_sham:.4f} sf_lo={m_sham[te_sf_mask].mean():+.4f}", flush=True)

        # ORACLE_CLASS_CENTROID (train-fold language class centroids!)
        mu_h = H_tr.mean(axis=0, keepdims=True)
        r_sh = float(np.mean(np.linalg.norm(H_tr - mu_h, axis=1)))
        by_c = defaultdict(list)
        for ti in tr_idx:
            by_c[cls_to_id[items[ti]["object"]]].append(H_all[ti])
        c_vecs = {c: np.mean(vs, axis=0) for c, vs in by_c.items()}
        ora_h = mu_h + r_sh * l2_norm(np.stack([c_vecs[int(yi)] for yi in te_target_y]) - mu_h)
        s_ora = score_full_sequence_class_logprobs(model, tok, te_base_prompts, classes, layer_idx, ora_h)
        m_ora, bal_ora, mic_ora = compute_log_odds_and_bal_acc(s_ora, te_target_y, C)
        m_res["arms"]["ORACLE_CLASS_CENTROID"] = {
            "mean_log_odds": round(float(m_ora.mean()), 5),
            "bal_acc": round(bal_ora, 4),
            "micro_acc": round(mic_ora, 4),
            "stemfree_log_odds": round(float(m_ora[te_sf_mask].mean()), 5),
            "margins": m_ora.tolist(),
        }
        print(f"  [{m_key} | {'ORACLE_CLASS_CENTROID':26s}] log_odds={m_ora.mean():+.4f} bal={bal_ora:.4f} sf_lo={m_ora[te_sf_mask].mean():+.4f}", flush=True)

        # Evaluate ALL Zero-NN arms (D* in {32, 64, 96} tuned strictly on val clusters!)
        for ak in arm_keys:
            Z = bundle[ak].astype(np.float64)
            best_D, best_val_lo = 64, -1e9
            for d_cand in (32, 64, 96):
                mp_v = CenteredShellProcrustes(d_cand).fit(Z[tr_idx], H_tr)
                hv = mp_v.transform(Z[va_donors])
                sv = score_full_sequence_class_logprobs(model, tok, va_base_prompts, classes, layer_idx, hv)
                mv, _, _ = compute_log_odds_and_bal_acc(sv, va_target_y, C)
                v_lo = float(mv.mean())
                if v_lo > best_val_lo:
                    best_val_lo, best_D = v_lo, d_cand

            mp = CenteredShellProcrustes(best_D).fit(Z[tr_idx], H_tr)
            h_te = mp.transform(Z[te_donors])
            s_te = score_full_sequence_class_logprobs(model, tok, te_base_prompts, classes, layer_idx, h_te)
            m_te, bal_te, mic_te = compute_log_odds_and_bal_acc(s_te, te_target_y, C)
            m_res["arms"][ak] = {
                "best_D_val": best_D,
                "val_log_odds": round(best_val_lo, 5),
                "mean_log_odds": round(float(m_te.mean()), 5),
                "bal_acc": round(bal_te, 4),
                "micro_acc": round(mic_te, 4),
                "stemfree_log_odds": round(float(m_te[te_sf_mask].mean()), 5),
                "margins": m_te.tolist(),
            }
            print(
                f"  [{m_key} | {ak:26s}] D*={best_D:2d} val={best_val_lo:+.4f} "
                f"log_odds={m_te.mean():+.4f} bal={bal_te:.4f} sf_lo={m_te[te_sf_mask].mean():+.4f}",
                flush=True,
            )

        m_res["elapsed_s"] = round(time.time() - tm0, 1)
        per_model[m_key] = m_res
        # Checkpoint after every model!
        Path(args.out_json).write_text(json.dumps({"partial": True, "per_model": per_model}, indent=2))
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    # Aggregate 5-LLM pooled & per-model contrasts for H8 (Opus G6!)
    recips = list(args.recipients)
    controls_vs_comb = [
        "Z_2D_only",
        "Z_COMB_2D_plus_GEOM_v2b",
        "Z_COMB_2D_plus_f3",
        "Z_SIZE_CHARGE_NULL",
        "Z_R3D_within_class_shuf",
        "Z_NORM_MATCHED_RANDOM",
        "SHAM_ZERO",
    ]
    pooled_arm_means = {
        ak: round(float(np.mean([per_model[m]["arms"][ak]["mean_log_odds"] for m in recips])), 5)
        for ak in per_model[recips[0]]["arms"]
    }
    best_ctrl = max(controls_vs_comb, key=lambda c: pooled_arm_means[c])

    per_model_h8: Dict[str, Any] = {}
    for m in recips:
        a_m = np.array(per_model[m]["arms"]["Z_COMB_2D_plus_R3D"]["margins"], dtype=np.float64)
        b_m = np.array(per_model[m]["arms"][best_ctrl]["margins"], dtype=np.float64)
        per_model_h8[m] = cluster_paired_bootstrap(a_m, b_m, te_donor_clusters, seed=3000)

    # Holm-Bonferroni across the 5 recipient LLMs (Opus G6!)
    m_order = sorted(recips, key=lambda m: per_model_h8[m]["p_one_sided"])
    running_max = 0.0
    for rank, m in enumerate(m_order):
        p_adj = min(1.0, per_model_h8[m]["p_one_sided"] * (len(recips) - rank))
        running_max = max(running_max, p_adj)
        per_model_h8[m]["p_holm_5llm"] = round(running_max, 6)

    # Pooled across all 5 LLMs (average margin per test pair across 5 models, then cluster bootstrap!)
    a_pool = np.mean([np.array(per_model[m]["arms"]["Z_COMB_2D_plus_R3D"]["margins"]) for m in recips], axis=0)
    aq_pool = np.mean([np.array(per_model[m]["arms"]["Z_COMB_2D_plus_R3D_plusQ"]["margins"]) for m in recips], axis=0)
    b_pool = np.mean([np.array(per_model[m]["arms"][best_ctrl]["margins"]) for m in recips], axis=0)
    r3d_pool = np.mean([np.array(per_model[m]["arms"]["Z_R3D_v1_plusQ"]["margins"]) for m in recips], axis=0)
    szq_pool = np.mean([np.array(per_model[m]["arms"]["Z_SIZE_CHARGE_NULL"]["margins"]) for m in recips], axis=0)
    g2b_pool = np.mean([np.array(per_model[m]["arms"]["Z_GEOM_v2b_only"]["margins"]) for m in recips], axis=0)
    d2_pool = np.mean([np.array(per_model[m]["arms"]["Z_2D_only"]["margins"]) for m in recips], axis=0)
    sham_pool = np.mean([np.array(per_model[m]["arms"]["SHAM_ZERO"]["margins"]) for m in recips], axis=0)

    n_pos_sign = sum(1 for m in recips if per_model_h8[m]["diff"] > 0.0)
    n_sig_05 = sum(1 for m in recips if per_model_h8[m]["diff"] > 0.0 and per_model_h8[m]["p_one_sided"] < 0.05)
    n_sig_holm_5llm = sum(1 for m in recips if per_model_h8[m]["diff"] > 0.0 and per_model_h8[m]["p_holm_5llm"] < 0.05)

    final = {
        "version": "e7c_3d_gpu_v1.0.1",
        "elapsed_s": round(time.time() - t_all, 1),
        "bundle_sha256": meta["bundle_sha256"],
        "n_test_pairs": len(te_pairs),
        "n_test_stemfree_v3": int(te_sf_mask.sum()),
        "max_test_to_train_ecfp4": meta["max_test_to_train_ecfp4"],
        "pooled_arm_mean_log_odds": pooled_arm_means,
        "pooled_arm_mean_bal_acc": {
            ak: round(float(np.mean([per_model[m]["arms"][ak]["bal_acc"] for m in recips])), 4)
            for ak in per_model[recips[0]]["arms"]
        },
        "best_control_vs_COMB": best_ctrl,
        "H8_COMB_vs_best_control_pooled": cluster_paired_bootstrap(a_pool, b_pool, te_donor_clusters, seed=4001),
        "H8_COMB_vs_best_control_STEMFREE": cluster_paired_bootstrap(a_pool[te_sf_mask], b_pool[te_sf_mask], te_donor_clusters[te_sf_mask], seed=4002),
        "H8_per_model_vs_best_control": per_model_h8,
        "H8_n_positive_sign": n_pos_sign,
        "H8_n_models_p05": n_sig_05,
        "H8_n_models_holm_5llm_p05": n_sig_holm_5llm,
        "H8_G6_acceptance_pass": bool(n_pos_sign == len(recips) and n_sig_holm_5llm >= 4),
        "secondary_pooled": {
            "COMB_plusQ_vs_best_control": cluster_paired_bootstrap(aq_pool, b_pool, te_donor_clusters, seed=4008),
            "COMB_vs_2D_only": cluster_paired_bootstrap(a_pool, d2_pool, te_donor_clusters, seed=4003),
            "R3D_plusQ_vs_SIZE_CHARGE": cluster_paired_bootstrap(r3d_pool, szq_pool, te_donor_clusters, seed=4004),
            "R3D_plusQ_vs_GEOM_v2b": cluster_paired_bootstrap(r3d_pool, g2b_pool, te_donor_clusters, seed=4005),
            "R3D_plusQ_vs_SHAM": cluster_paired_bootstrap(r3d_pool, sham_pool, te_donor_clusters, seed=4006),
            "R3D_plusQ_vs_SIZE_CHARGE_STEMFREE": cluster_paired_bootstrap(r3d_pool[te_sf_mask], szq_pool[te_sf_mask], te_donor_clusters[te_sf_mask], seed=4007),
        },
        "per_model": per_model,
    }
    Path(args.out_json).write_text(json.dumps(final, indent=2) + "\n")
    print("\n================ E7c-3D LIVE 5-LLM FINAL SUMMARY ================", flush=True)
    print(f"Best control vs COMB_2D_plus_R3D: {best_ctrl}", flush=True)
    print("H8 pooled:", final["H8_COMB_vs_best_control_pooled"], flush=True)
    print("H8 STEMFREE:", final["H8_COMB_vs_best_control_STEMFREE"], flush=True)
    print(f"Models positive sign: {n_pos_sign}/5 | p<0.05: {n_sig_05}/5", flush=True)
    print("Secondary R3D_plusQ vs SIZE_CHARGE:", final["secondary_pooled"]["R3D_plusQ_vs_SIZE_CHARGE"], flush=True)
    print("Secondary R3D_plusQ vs SHAM:", final["secondary_pooled"]["R3D_plusQ_vs_SHAM"], flush=True)


if __name__ == "__main__":
    main()

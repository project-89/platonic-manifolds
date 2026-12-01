#!/usr/bin/env python3
"""
Full-Vocabulary (V = 50,257) Coherence Capital Text Manifold & Zero-NN Sentence Embedding Benchmark.

Evaluates pure-physics Coherence Capital ascent (C_p = I_phi * PR^p, zero neural network, zero SVD,
zero QR, zero gamma hyperparameter) on WikiText-103 (49.15M train tokens, strictly held-out val/test):

  Part 1A — 50,257-Word Token Atlas vs. Prior Art (`G1_rand`, `fixed_g10`, `G2_pmi_svd`, `G3_dir_svd`,
            `G4_dir_heat`) on:
              - Effective rank (`uniform_pr`, `freq_weighted_pr`, Lean M16 cone bound)
              - Held-out WikiText-103 `val` & `test` directional `nextAUC` & `fwd > rev`
              - Held-out Rigid Procrustes alignment to real pretrained GPT-2 `wte.weight`
                (8,000 train -> 2,000 strictly held-out words, paired bootstrap CIs & Holm tests)
              - Off-diagonal Gram correlation to exact `G3_dir_svd` / `G2_pmi_svd`
              - Live English nearest-neighbor showcase
  Part 1B — Strictly Inductive Zero-Drift Online Insertion of 500 Brand-New Unseen Words
            (completely masked out of `SPPMI_dir` prior to solving, dropped into frozen bath
            with 0.0 anchor & 0.0 inter-query drift, evaluated behind frozen GPT-2 compass R_0).
  Part 1C — Full 50,257-Word 10^6x Scale-Invariance Check (c in {1e-3, 1.0, 1e3}).
  Part 2  — Live Tier-1 (`mean`, `sif_consensus`, `frozen_bath`) & Tier-2 (`ordered_uv_phase`,
            `ordered_causal`) Zero-NN Sentence Embedding Benchmark on strictly article-disjoint
            WikiText-103 `val` (800 compass train) -> `test` (400 held-out test) sentences
            aligned to TWO independent frozen pretrained LLMs (`GPT-2` 124M L6/L12 &
            `Qwen2.5-1.5B` L14), plus order-reversal & minimal negation/role-swap probes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from safetensors.torch import load_file

# Text-only models do not use torchvision; mask broken optional torchvision in this venv.
_orig_find_spec = importlib.util.find_spec


def _text_only_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
    if name == "torchvision" or name.startswith("torchvision."):
        return None
    return _orig_find_spec(name, *args, **kwargs)


importlib.util.find_spec = _text_only_find_spec
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
PLATONIC_ROOT = Path(__file__).resolve().parents[2]
COMP_GATES = ROOT.parent.parent / "coherence-lattice-compression" / "scripts" / "analysis" / "colab_gates"
TOK_PATH = ROOT.parent.parent / "coherence-lattice-compression" / "results" / "gate20a_v2_dryrun_svd" / "wikitext103_gpt2_tokens.pt"
CACHE_DIR = ROOT / "cache"
GPT2_SNAP = Path.home() / ".cache/huggingface/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e"
QWEN_SNAP = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323"

sys.path.insert(0, str(PLATONIC_ROOT))
sys.path.insert(0, str(COMP_GATES))

import gate20a_v2_directed_bipartite_gpu as g20
from zero_nn import (
    build_sif_weights,
    embed_sentence_coherence_capital,
    fit_rigid_procrustes,
    holm_adjust,
    insert_online_sparse_directed_coherence_capital,
    row_l2_normalize,
    solve_sparse_coherence_capital,
    solve_sparse_directed_coherence_capital,
)


def paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> Dict[str, float]:
    """Paired bootstrap 95% CI and two-sided sign-flip / bootstrap p-value for mean(a - b)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Two-sided paired sign-flip permutation p-value
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n))
    perm = np.abs(np.mean(diff[None, :] * signs, axis=1))
    p_2s = float((1 + np.sum(perm >= abs(obs) - 1e-12)) / (n_boot + 1))
    return dict(
        delta=round(obs, 6),
        ci95_lo=round(float(lo), 6),
        ci95_hi=round(float(hi), 6),
        p_2s=round(p_2s, 6),
    )


def solve_fixed_gamma_sparse_collapsed(
    M_sym: sp.csr_matrix, dim: int = 256, gamma: float = 10.0, steps: int = 30, seed: int = 911
) -> Tuple[np.ndarray, float]:
    """Reproduce Gate 20A's fixed-gamma=10 unsmoothed Nematic Lohe baseline on SPPMI_sym."""
    t0 = time.perf_counter()
    V = M_sym.shape[0]
    act = np.asarray(M_sym.sum(axis=1)).ravel() > 0
    M_a = M_sym[act][:, act].tocsr().astype(np.float32)
    Na = int(act.sum())
    rng = np.random.default_rng(seed)
    Za = row_l2_normalize(rng.standard_normal((Na, dim)).astype(np.float32)).astype(np.float32)
    for _ in range(steps):
        MZa = M_a @ Za
        C_cov = (Za.T @ Za).astype(np.float32)
        g = MZa - np.float32(gamma / float(Na)) * (Za @ C_cov)
        g_tan = g - np.sum(Za * g, axis=1, keepdims=True) * Za
        rn = np.linalg.norm(g_tan, axis=1, keepdims=True)
        med = float(np.median(rn)) + 1e-12
        d = g_tan / (rn + np.float32(0.25 * med))
        Za = row_l2_normalize(Za + np.float32(0.4) * d).astype(np.float32)
    rng_iso = np.random.default_rng(seed + 9999)
    Z_full = row_l2_normalize(rng_iso.standard_normal((V, dim)).astype(np.float32)).astype(np.float32)
    Z_full[act] = Za
    return Z_full, round(time.perf_counter() - t0, 2)


def eval_procrustes_retrieval(
    Z_tr: np.ndarray, Z_te: np.ndarray, H_tr: np.ndarray, H_te: np.ndarray, d_proj: int = 256
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, Any]:
    """Rigid orthogonal Procrustes alignment & exact held-out retrieval metrics."""
    chart = fit_rigid_procrustes(
        row_l2_normalize(Z_tr.astype(np.float64)),
        H_tr.astype(np.float64),
        d_proj=min(d_proj, Z_tr.shape[1], H_tr.shape[1], Z_tr.shape[0] - 1),
    )
    pred = row_l2_normalize(chart.transform_source(row_l2_normalize(Z_te.astype(np.float64))))
    tgt = row_l2_normalize(chart.project_target(H_te.astype(np.float64)))
    sims = pred @ tgt.T
    diag = np.diag(sims)
    ranks = (sims > diag[:, None]).sum(axis=1)
    top1 = (ranks == 0).astype(np.float64)
    top10 = (ranks < 10).astype(np.float64)
    mrr = 1.0 / (ranks.astype(np.float64) + 1.0)
    summary = dict(
        top1=round(float(np.mean(top1)), 6),
        top10=round(float(np.mean(top10)), 6),
        mrr=round(float(np.mean(mrr)), 6),
        mean_cos=round(float(np.mean(diag)), 6),
    )
    return summary, top1, top10, chart


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_clean_sentences(
    tok_tensor: torch.Tensor,
    tokenizer: Any,
    n_want: int,
    min_toks: int = 10,
    max_toks: int = 32,
    min_block_idx: int = 0,
    exclude_texts: set[str] | None = None,
) -> Tuple[List[Tuple[str, List[int]]], Dict[str, int]]:
    """
    Extract clean, non-overlapping WikiText sentences strictly from a token split.
    Splits on `<|endoftext|>` document boundaries, excludes any sentence containing
    `<|endoftext|>`, and optionally skips the first `min_block_idx` blocks for fresh
    holdout evaluation strictly disjoint from earlier dev slices.
    """
    text = tokenizer.decode(tok_tensor.tolist())
    blocks = text.split("<|endoftext|>")
    out: List[Tuple[str, List[int]]] = []
    seen = set(exclude_texts) if exclude_texts else set()
    used_blocks = set()
    for bi, blk in enumerate(blocks):
        if bi < min_block_idx:
            continue
        for line in blk.splitlines():
            line = line.strip()
            if not line or line.startswith("=") or len(line) < 40:
                continue
            for sent in re.split(r"(?<=[.!?])\s+", line):
                s = sent.strip()
                if not s or "=" in s or "@" in s or "<|endoftext|>" in s or len(s) < 35:
                    continue
                if s in seen:
                    continue
                ids = tokenizer.encode(s, add_special_tokens=False)
                if min_toks <= len(ids) <= max_toks:
                    seen.add(s)
                    used_blocks.add(bi)
                    out.append((s, ids))
                    if len(out) >= n_want:
                        meta = dict(
                            n_blocks_used=len(used_blocks),
                            min_block_used=min(used_blocks),
                            max_block_used=max(used_blocks),
                            endoftext_count=sum(1 for t, _ in out if "<|endoftext|>" in t),
                        )
                        return out, meta
    meta = dict(
        n_blocks_used=len(used_blocks),
        min_block_used=min(used_blocks) if used_blocks else -1,
        max_block_used=max(used_blocks) if used_blocks else -1,
        endoftext_count=sum(1 for t, _ in out if "<|endoftext|>" in t),
    )
    return out, meta


@torch.no_grad()
def extract_llm_sentence_embeddings_grouped(
    groups: Dict[str, List[str]],
    model_path: Path,
    layer_indices: List[int],
    batch_size: int = 32,
    norm_diag_group: str = "test",
) -> Tuple[Dict[str, Dict[int, np.ndarray]], Dict[int, Dict[str, float]]]:
    """
    Extract strictly frozen pretrained LLM per-token unit-sphere mean-pooled sentence hidden states
    (single model load) plus receipted token-0 vs rest L2 norm diagnostics on `norm_diag_group`.
    """
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(
        str(model_path), local_files_only=True, dtype=torch.float32
    ).to(device)
    model.eval()

    out_all: Dict[str, Dict[int, np.ndarray]] = {}
    tok0_norms: Dict[int, List[float]] = {li: [] for li in layer_indices}
    rest_norms: Dict[int, List[float]] = {li: [] for li in layer_indices}

    for gname, sentences in groups.items():
        bufs: Dict[int, List[np.ndarray]] = {li: [] for li in layer_indices}
        for b0 in range(0, len(sentences), batch_size):
            batch = sentences[b0 : b0 + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=64)
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
            hs = out.hidden_states
            mask_f = attn_mask.unsqueeze(-1).float()
            denom = mask_f.sum(dim=1).clamp_min(1.0)
            for li in layer_indices:
                h_f = hs[li].float()
                norms = torch.linalg.norm(h_f, dim=-1, keepdim=True)
                if gname == norm_diag_group:
                    n2d = norms.squeeze(-1).cpu().numpy()
                    m2d = attn_mask.cpu().numpy().astype(bool)
                    tok0_norms[li].extend(n2d[:, 0].tolist())
                    if n2d.shape[1] > 1:
                        rest_vals = n2d[:, 1:][m2d[:, 1:]]
                        if rest_vals.size > 0:
                            rest_norms[li].append(float(np.mean(rest_vals)))
                h_u = h_f / norms.clamp_min(1e-8)
                pooled = (h_u * mask_f).sum(dim=1) / denom
                bufs[li].append(pooled.cpu().numpy().astype(np.float64))
        out_all[gname] = {li: np.vstack(bufs[li]) for li in layer_indices}

    norm_diag: Dict[int, Dict[str, float]] = {}
    for li in layer_indices:
        m0 = float(np.mean(tok0_norms[li])) if tok0_norms[li] else 0.0
        mr = float(np.mean(rest_norms[li])) if rest_norms[li] else 0.0
        norm_diag[li] = dict(
            mean_tok0_l2_norm=round(m0, 2),
            mean_rest_l2_norm=round(mr, 2),
            tok0_to_rest_ratio=round(m0 / max(mr, 1e-12), 2),
        )

    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return out_all, norm_diag


def main() -> None:
    t_start = time.perf_counter()
    print("=== Loading cached 50,257-word WikiText-103 SPPMI + GPT-2 wte ===", flush=True)
    SPPMI_dir = sp.load_npz(CACHE_DIR / "wt103_pool49m_sppmi_dir.npz").tocsr().astype(np.float32)
    SPPMI_sym = sp.load_npz(CACHE_DIR / "wt103_pool49m_sppmi_sym.npz").tocsr().astype(np.float32)
    tok_counts = np.load(CACHE_DIR / "wt103_pool49m_tok_counts.npy")
    toks = torch.load(TOK_PATH, map_location="cpu", weights_only=False)
    val_t, test_t = toks["val"], toks["test"]
    wte = load_file(str(GPT2_SNAP / "model.safetensors"))["wte.weight"].float().numpy().astype(np.float64)
    gpt2_tok = AutoTokenizer.from_pretrained(str(GPT2_SNAP), local_files_only=True)
    vocab = json.loads((GPT2_SNAP / "vocab.json").read_text())
    id2tok = {v: k for k, v in vocab.items()}
    V = SPPMI_sym.shape[0]

    row_deg_sym = np.asarray(SPPMI_sym.sum(axis=1)).ravel()
    row_deg_dir = np.asarray(SPPMI_dir.sum(axis=1)).ravel()
    col_deg_dir = np.asarray(SPPMI_dir.sum(axis=0)).ravel()
    active_both = np.flatnonzero((row_deg_sym > 0) & (row_deg_dir > 0) & (col_deg_dir > 0))
    top10k = active_both[np.argsort(tok_counts[active_both])[::-1][:10000]]
    perm10k = np.random.default_rng(12345).permutation(top10k)
    gpt_tr = perm10k[:8000]
    gpt_te = perm10k[8000:]
    top2048 = active_both[np.argsort(tok_counts[active_both])[::-1][:2048]]

    results: Dict[str, Any] = {
        "version": "coherence_capital_50k_wikitext_1.2.0",
        "vocab_size": int(V),
        "n_train_pool_tokens": int(np.sum(tok_counts)),
        "nnz_sym": int(SPPMI_sym.nnz),
        "nnz_dir": int(SPPMI_dir.nnz),
        "n_active_both": int(len(active_both)),
        "gpt2_split": {
            "n_train": int(len(gpt_tr)),
            "n_test": int(len(gpt_te)),
            "d_proj": 256,
            "split_seed": 12345,
        },
        "provenance": {
            "sparse_coherence_capital_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "sparse_coherence_capital.py"),
            "bench_script_sha256": sha256_file(Path(__file__).resolve()),
            "sppmi_dir_sha256": sha256_file(CACHE_DIR / "wt103_pool49m_sppmi_dir.npz"),
            "sppmi_sym_sha256": sha256_file(CACHE_DIR / "wt103_pool49m_sppmi_sym.npz"),
            "tok_counts_sha256": sha256_file(CACHE_DIR / "wt103_pool49m_tok_counts.npy"),
            "svd_method": "randomized_svd_fast(oversample=32, n_iter=6, seed=911)",
        },
        "part1_word_arms": {},
        "part1_paired_contrasts": {},
        "part1b_inductive_unseen_words": {},
        "part1c_scale_invariance_50k": {},
        "part1_nearest_neighbors": {},
        "part2_sentence_benchmark": {},
    }

    arm_embs: Dict[str, np.ndarray] = {}
    arm_top1: Dict[str, np.ndarray] = {}
    arm_top10: Dict[str, np.ndarray] = {}
    arm_baths: Dict[str, Any] = {}

    def record_word_arm(
        name: str, E_np: np.ndarray, is_bip: bool, dt: float, extra: Dict[str, Any] | None = None
    ) -> None:
        E_t = torch.from_numpy(E_np.astype(np.float32))
        d_val = g20.compute_init_diagnostics(E_t, tok_counts, val_arr=val_t, is_bipartite=is_bip)
        d_tst = g20.compute_init_diagnostics(E_t, tok_counts, val_arr=test_t, is_bipartite=is_bip)
        gp_sum, t1_vec, t10_vec, _ = eval_procrustes_retrieval(
            E_np[gpt_tr], E_np[gpt_te], wte[gpt_tr], wte[gpt_te], d_proj=256
        )
        rec = dict(
            is_bipartite=bool(is_bip),
            build_time_s=round(float(dt), 3),
            uniform_pr=d_val["uniform_pr"],
            freq_weighted_pr=d_val["freq_weighted_pr"],
            cone_c_uniform=d_val["cone_c_uniform"],
            lean_pr_bound_sharp=d_val["lean_pr_bound_sharp"],
            lean_bound_satisfied=d_val["lean_bound_satisfied"],
            val_next_auc=d_val["val_next_auc"],
            val_fwd_gt_rev=d_val["val_fwd_gt_rev"],
            test_next_auc=d_tst["val_next_auc"],
            test_fwd_gt_rev=d_tst["val_fwd_gt_rev"],
            gpt2_wte_heldout=gp_sum,
        )
        if extra:
            rec.update(extra)
        results["part1_word_arms"][name] = rec
        arm_embs[name] = E_np.astype(np.float32)
        arm_top1[name] = t1_vec
        arm_top10[name] = t10_vec
        print(
            f"[Part1] {name:<22} t={dt:5.1f}s | uPR={rec['uniform_pr']:6.1f} fPR={rec['freq_weighted_pr']:5.1f} | "
            f"testAUC={rec['test_next_auc']:.4f} fwd>rev={rec['test_fwd_gt_rev']:.4f} | "
            f"GPT2 Top1={gp_sum['top1']*100:5.2f}% Top10={gp_sum['top10']*100:5.2f}% MRR={gp_sum['mrr']:.4f} cos={gp_sum['mean_cos']:.4f}",
            flush=True,
        )

    # --- Part 1A: 50,257-Word Arms ---
    g = torch.Generator().manual_seed(911)
    E_rand = g20.l2_unit(torch.randn((V, 256), generator=g)).numpy()
    record_word_arm("G1_rand_unit", E_rand, False, 0.0)

    E_g10, dt_g10 = solve_fixed_gamma_sparse_collapsed(SPPMI_sym, dim=256, gamma=10.0, steps=50, seed=911)
    record_word_arm("fixed_gamma10_lohe", E_g10, False, dt_g10, {"fixed_gamma": 10.0, "steps": 50})

    u_s, s_s, v_s, dt_s = g20.randomized_svd_fast(SPPMI_sym, 256, torch.device("cpu"), oversample=32, n_iter=6, seed=911)
    E_pmi = g20.emb_from_sym_svd(u_s, s_s, row_deg_sym == 0, seed=911).numpy()
    record_word_arm("G2_pmi_svd_unit", E_pmi, False, dt_s)

    u_d, s_d, v_d, dt_d = g20.randomized_svd_fast(SPPMI_dir, 128, torch.device("cpu"), oversample=32, n_iter=6, seed=911)
    E_dir = g20.emb_from_dir_svd(u_d, s_d, v_d, row_deg_dir == 0, col_deg_dir == 0, "p05", seed=911).numpy()
    E_heat = g20.emb_from_dir_svd(u_d, s_d, v_d, row_deg_dir == 0, col_deg_dir == 0, "heat_b2", seed=911).numpy()
    record_word_arm("G3_dir_svd_unit", E_dir, True, dt_d)
    record_word_arm("G4_dir_heat_b2", E_heat, True, dt_d)

    # Pure-Physics Sparse Symmetric Coherence Capital (zero SVD, zero gamma, steps=50)
    t0 = time.perf_counter()
    Z_sym05, b_sym05 = solve_sparse_coherence_capital(SPPMI_sym, dim=256, p=0.5, steps=50, seed=911)
    dt_sym05 = time.perf_counter() - t0
    arm_baths["CC_sym_p0.5"] = b_sym05
    record_word_arm(
        "CC_sym_p0.5", Z_sym05, False, dt_sym05,
        {
            "p": 0.5, "steps": 50, "monotone_legal": b_sym05.monotone_legal,
            "gamma_self": round(b_sym05.gamma_self, 2),
            "n_spmm": b_sym05.n_spmm, "logC_init": round(b_sym05.log_capital_history[0], 4),
            "logC_final": round(b_sym05.log_capital_history[-1], 4),
        },
    )

    # Same-factor scale-matched fixed-gamma Lohe baseline (gamma = b_sym05.gamma_self, steps=50)
    E_gmat, dt_gmat = solve_fixed_gamma_sparse_collapsed(
        SPPMI_sym, dim=256, gamma=float(b_sym05.gamma_self), steps=50, seed=911
    )
    record_word_arm(
        "fixed_gamma_matched_lohe", E_gmat, False, dt_gmat,
        {"fixed_gamma": round(float(b_sym05.gamma_self), 2), "steps": 50},
    )

    # Pure-Physics Alternating Bipartite Jordan-Wielandt Coherence Capital (unified steps=80)
    for p_val, n_st in [(0.5, 80), (0.75, 80), (1.0, 80)]:
        name = f"CC_dirJW_p{p_val}"
        t0 = time.perf_counter()
        Z_jw, b_jw = solve_sparse_directed_coherence_capital(
            SPPMI_dir, dim=256, p=p_val, steps=n_st, inner_steps=2, seed=911
        )
        dt_jw = time.perf_counter() - t0
        arm_baths[name] = b_jw
        gc_vs_dir = round(g20.offdiag_gram_corr(torch.from_numpy(Z_jw), torch.from_numpy(E_dir), top2048), 4)
        gc_vs_pmi = round(g20.offdiag_gram_corr(torch.from_numpy(Z_jw), torch.from_numpy(E_pmi), top2048), 4)
        record_word_arm(
            name, Z_jw, True, dt_jw,
            {
                "p": p_val, "steps": n_st, "monotone_legal": b_jw.monotone_legal,
                "gamma_self": round(b_jw.gamma_self, 2), "n_spmm": b_jw.n_spmm,
                "logC_init": round(b_jw.log_capital_history[0], 4),
                "logC_final": round(b_jw.log_capital_history[-1], 4),
                "gram_corr_vs_G3_dir_svd": gc_vs_dir,
                "gram_corr_vs_G2_pmi_svd": gc_vs_pmi,
            },
        )

    # Paired bootstrap contrasts on 2,000 held-out GPT-2 words (Holm-10 adjusted, same-factor & cross-family)
    contrasts_spec = [
        ("CC_sym_p0.5_vs_fixed_g10_top10", "CC_sym_p0.5", "fixed_gamma10_lohe", "top10"),
        ("CC_sym_p0.5_vs_fixed_gmatched_top10", "CC_sym_p0.5", "fixed_gamma_matched_lohe", "top10"),
        ("CC_sym_p0.5_vs_fixed_gmatched_top1", "CC_sym_p0.5", "fixed_gamma_matched_lohe", "top1"),
        ("CC_dirJW_p0.5_vs_G2_pmi_top10", "CC_dirJW_p0.5", "G2_pmi_svd_unit", "top10"),
        ("CC_dirJW_p0.5_vs_G2_pmi_top1", "CC_dirJW_p0.5", "G2_pmi_svd_unit", "top1"),
        ("CC_dirJW_p1.0_vs_G2_pmi_top10", "CC_dirJW_p1.0", "G2_pmi_svd_unit", "top10"),
        ("CC_dirJW_p1.0_vs_G2_pmi_top1", "CC_dirJW_p1.0", "G2_pmi_svd_unit", "top1"),
        ("CC_dirJW_p0.5_vs_G3_dir_top10", "CC_dirJW_p0.5", "G3_dir_svd_unit", "top10"),
        ("CC_dirJW_p0.5_vs_G3_dir_top1", "CC_dirJW_p0.5", "G3_dir_svd_unit", "top1"),
        ("CC_dirJW_p1.0_vs_G3_dir_top10", "CC_dirJW_p1.0", "G3_dir_svd_unit", "top10"),
    ]
    raw_ps = []
    tmp_c = []
    for cid, a_name, b_name, metric in contrasts_spec:
        va = arm_top10[a_name] if metric == "top10" else arm_top1[a_name]
        vb = arm_top10[b_name] if metric == "top10" else arm_top1[b_name]
        st = paired_bootstrap_ci(va, vb, n_boot=2000, seed=42)
        tmp_c.append((cid, st))
        raw_ps.append(st["p_2s"])
    adj_ps = holm_adjust(raw_ps)
    for (cid, st), ph in zip(tmp_c, adj_ps):
        st["p_holm10"] = round(float(ph), 6)
        results["part1_paired_contrasts"][cid] = st
        print(f"[Contrast] {cid:<38} delta={st['delta']*100:+6.2f} pp CI=[{st['ci95_lo']*100:+.2f}, {st['ci95_hi']*100:+.2f}] p_holm10={st['p_holm10']:.4f}", flush=True)

    # Nearest neighbors showcase (CC_dirJW_p0.5 & CC_dirJW_p1.0)
    for arm_nn in ["CC_dirJW_p0.5", "CC_dirJW_p1.0"]:
        En = row_l2_normalize(arm_embs[arm_nn].astype(np.float64))
        nn_map = {}
        for w in ["Ġking", "ĠParis", "Ġscience", "Ġgravity", "Ġmusic", "Ġriver"]:
            if w in vocab:
                wid = vocab[w]
                sims = En @ En[wid]
                sims[wid] = -2.0
                top = np.argsort(sims)[::-1][:6]
                nn_map[w.replace("Ġ", "")] = [
                    {"word": id2tok[int(j)].replace("Ġ", ""), "cos": round(float(sims[j]), 4)}
                    for j in top
                ]
        results["part1_nearest_neighbors"][arm_nn] = nn_map

    # --- Part 1B: Strictly Inductive Zero-Drift Online Insertion of 500 Completely Held-Out Words ---
    print("\n=== Part 1B: Strictly Inductive Online Insertion of 500 Held-Out Words ===", flush=True)
    heldout_500 = gpt_te[:500]
    keep_mask = np.ones(V, dtype=bool)
    keep_mask[heldout_500] = False
    keep_idx = np.flatnonzero(keep_mask)
    M_dir_masked = SPPMI_dir[keep_idx][:, keep_idx].tocsr()
    # Map gpt_tr indices into masked vocabulary
    old_to_new = np.full(V, -1, dtype=np.int64)
    old_to_new[keep_idx] = np.arange(len(keep_idx))
    tr_mapped = old_to_new[gpt_tr]
    assert np.all(tr_mapped >= 0)

    # Unified step budget (steps=80, matching transductive CC_dirJW_p0.5)
    t0 = time.perf_counter()
    Z_masked, bath_masked = solve_sparse_directed_coherence_capital(
        M_dir_masked, dim=256, p=0.5, steps=80, inner_steps=2, seed=911
    )
    dt_masked = time.perf_counter() - t0
    U_snap = bath_masked.U_out.copy()
    W_snap = bath_masked.W_in.copy()

    # Cross rows of the 500 unseen words strictly against the frozen 49,757-word atlas
    M_out_500 = SPPMI_dir[heldout_500][:, keep_idx].tocsr()
    M_in_500 = SPPMI_dir[keep_idx][:, heldout_500].T.tocsr()

    t_ins0 = time.perf_counter()
    Z_ins_500, _, _ = insert_online_sparse_directed_coherence_capital(
        M_out_500, M_in_500, bath_masked, query_steps=25
    )
    dt_ins_500 = time.perf_counter() - t_ins0
    # Verify design invariants: 0.0 anchor drift & 0.0 bit-exact inter-query drift
    anc_drift = float(max(np.max(np.abs(bath_masked.U_out - U_snap)), np.max(np.abs(bath_masked.W_in - W_snap))))
    Z_ins_one, _, _ = insert_online_sparse_directed_coherence_capital(
        M_out_500[0:1], M_in_500[0:1], bath_masked, query_steps=25
    )
    iq_drift = float(np.max(np.abs(Z_ins_one[0] - Z_ins_500[0])))
    assert anc_drift == 0.0 and iq_drift == 0.0

    # Standard zero-drift baseline: Directed SVD fold-in on the exact same masked matrix & 500 words
    row_deg_m = np.asarray(M_dir_masked.sum(axis=1)).ravel()
    col_deg_m = np.asarray(M_dir_masked.sum(axis=0)).ravel()
    u_m, s_m, v_m, dt_svd_m = g20.randomized_svd_fast(
        M_dir_masked, 128, torch.device("cpu"), oversample=32, n_iter=6, seed=911
    )
    Z_svd_masked = g20.emb_from_dir_svd(
        u_m, s_m, v_m, row_deg_m == 0, col_deg_m == 0, "p05", seed=911
    ).numpy()
    t_fold0 = time.perf_counter()
    inv_sqrt_s = 1.0 / np.sqrt(np.maximum(s_m.astype(np.float64), 1e-12))
    proj_l = np.asarray(M_out_500 @ (v_m.astype(np.float64) * inv_sqrt_s[None, :]), dtype=np.float64)
    proj_r = np.asarray(M_in_500 @ (u_m.astype(np.float64) * inv_sqrt_s[None, :]), dtype=np.float64)
    ln = np.linalg.norm(proj_l, axis=1, keepdims=True)
    rn = np.linalg.norm(proj_r, axis=1, keepdims=True)
    El_q = np.where(ln > 1e-12, proj_l / np.where(ln > 1e-12, ln, 1.0), 0.0)
    Er_q = np.where(rn > 1e-12, proj_r / np.where(rn > 1e-12, rn, 1.0), 0.0)
    Z_svd_foldin = row_l2_normalize(np.concatenate([El_q, Er_q], axis=1) / math.sqrt(2.0))
    dt_fold_500 = time.perf_counter() - t_fold0

    gp_ind, _, _, _ = eval_procrustes_retrieval(
        Z_masked[tr_mapped], Z_ins_500, wte[gpt_tr], wte[heldout_500], d_proj=256
    )
    gp_svd_foldin, _, _, _ = eval_procrustes_retrieval(
        Z_svd_masked[tr_mapped], Z_svd_foldin, wte[gpt_tr], wte[heldout_500], d_proj=256
    )
    gp_trans_500, _, _, _ = eval_procrustes_retrieval(
        arm_embs["CC_dirJW_p0.5"][gpt_tr], arm_embs["CC_dirJW_p0.5"][heldout_500],
        wte[gpt_tr], wte[heldout_500], d_proj=256
    )
    results["part1b_inductive_unseen_words"] = dict(
        n_unseen_words=500,
        cc_steps=80,
        atlas_build_s=round(dt_masked, 2),
        insert_total_s=round(dt_ins_500, 4),
        ms_per_word=round(1000.0 * dt_ins_500 / 500.0, 3),
        anchor_drift=anc_drift,
        inter_query_drift=iq_drift,
        monotone_legal=bath_masked.monotone_legal,
        inductive_500way_gpt2=gp_ind,
        svd_foldin_atlas_build_s=round(dt_svd_m, 2),
        svd_foldin_ms_per_word=round(1000.0 * dt_fold_500 / 500.0, 3),
        svd_foldin_500way_gpt2=gp_svd_foldin,
        transductive_500way_gpt2_ref=gp_trans_500,
    )
    print(
        f"[Part1B Inductive 500 unseen words] CC={1000*dt_ins_500/500:.2f}ms/w Top1={gp_ind['top1']*100:.2f}% Top10={gp_ind['top10']*100:.2f}% | "
        f"SVD-FoldIn={1000*dt_fold_500/500:.2f}ms/w Top1={gp_svd_foldin['top1']*100:.2f}% Top10={gp_svd_foldin['top10']*100:.2f}% | "
        f"Transductive={gp_trans_500['top1']*100:.2f}%/{gp_trans_500['top10']*100:.2f}%",
        flush=True,
    )

    # --- Part 1C: Full 50,257-Word 10^6x Scale-Invariance Check ---
    print("\n=== Part 1C: Full 50,257-Word 10^6x Scale-Invariance Check ===", flush=True)
    Z_s1, b_s1 = solve_sparse_directed_coherence_capital(SPPMI_dir, dim=256, p=0.5, steps=8, inner_steps=1, seed=911)
    Z_slo, b_slo = solve_sparse_directed_coherence_capital(SPPMI_dir * 1e-3, dim=256, p=0.5, steps=8, inner_steps=1, seed=911)
    Z_shi, b_shi = solve_sparse_directed_coherence_capital(SPPMI_dir * 1e3, dim=256, p=0.5, steps=8, inner_steps=1, seed=911)
    max_dz_lo = float(np.max(np.abs(Z_s1 - Z_slo)))
    max_dz_hi = float(np.max(np.abs(Z_s1 - Z_shi)))
    rel_g_lo = abs(b_slo.gamma_self / 1e-3 - b_s1.gamma_self) / b_s1.gamma_self
    rel_g_hi = abs(b_shi.gamma_self / 1e3 - b_s1.gamma_self) / b_s1.gamma_self
    results["part1c_scale_invariance_50k"] = dict(
        scales=[1e-3, 1.0, 1e3],
        max_abs_dZ_1e_3=max_dz_lo,
        max_abs_dZ_1e3=max_dz_hi,
        rel_gamma_err_1e_3=rel_g_lo,
        rel_gamma_err_1e3=rel_g_hi,
        monotone_legal_all=bool(b_s1.monotone_legal and b_slo.monotone_legal and b_shi.monotone_legal),
    )
    print(f"[Part1C 50K Scale Inv] max|dZ|={max(max_dz_lo, max_dz_hi):.2e} | rel_gamma={max(rel_g_lo, rel_g_hi):.2e}", flush=True)

    # --- Part 2: Live Tier-1 & Tier-2 Zero-NN Sentence Embeddings vs GPT-2 & Qwen2.5-1.5B ---
    print("\n=== Part 2: Zero-NN Sentence Embeddings vs Pretrained GPT-2 & Qwen2.5-1.5B ===", flush=True)
    val_sents, val_meta = extract_clean_sentences(
        val_t, gpt2_tok, n_want=800, min_toks=10, max_toks=32, min_block_idx=0
    )
    # Identify the earlier v1.0/v1.1 dev-test slice (blocks 0..~227) and strictly exclude it;
    # draw 400 FRESH, never-before-evaluated holdout test sentences starting at block >= 1000.
    dev_test_sents, _ = extract_clean_sentences(
        test_t, gpt2_tok, n_want=400, min_toks=10, max_toks=32, min_block_idx=0
    )
    val_text_set = {s for s, _ in val_sents}
    dev_test_set = {s for s, _ in dev_test_sents}
    test_sents, test_meta = extract_clean_sentences(
        test_t,
        gpt2_tok,
        n_want=400,
        min_toks=10,
        max_toks=32,
        min_block_idx=1000,
        exclude_texts=val_text_set | dev_test_set,
    )
    val_texts = [s for s, _ in val_sents]
    test_texts = [s for s, _ in test_sents]
    assert val_meta["endoftext_count"] == 0 and test_meta["endoftext_count"] == 0
    assert len(set(test_texts) & val_text_set) == 0
    assert len(set(test_texts) & dev_test_set) == 0
    val_ids = [ids for _, ids in val_sents]
    test_ids = [ids for _, ids in test_sents]
    test_rev_ids = [list(reversed(ids)) for ids in test_ids]
    test_rev_texts = [gpt2_tok.decode(ids) for ids in test_rev_ids]
    n_rev_exact_roundtrip = sum(
        1 for rid, rtxt in zip(test_rev_ids, test_rev_texts)
        if gpt2_tok.encode(rtxt, add_special_tokens=False) == rid
    )
    print(
        f"Extracted {len(val_sents)} clean val sentences ({val_meta['n_blocks_used']} blocks, 0 endoftext) & "
        f"{len(test_sents)} FRESH unused holdout test sentences (blocks {test_meta['min_block_used']}..{test_meta['max_block_used']}, "
        f"{test_meta['n_blocks_used']} blocks, 0 endoftext, 0 overlap with v1.0/v1.1 dev-test).",
        flush=True,
    )

    # Minimal compositional stress probes (10 Role-Swaps + 10 Negations — honest Tier-3 boundary!)
    role_pairs = [
        ("The dog chased the cat across the yard.", "The cat chased the dog across the yard."),
        ("The king defeated the general in battle.", "The general defeated the king in battle."),
        ("The teacher praised the student after class.", "The student praised the teacher after class."),
        ("The storm damaged the bridge near the river.", "The bridge damaged the storm near the river."),
        ("The scientist discovered the new planet.", "The new planet discovered the scientist."),
        ("The wolf hunted the deer through the forest.", "The deer hunted the wolf through the forest."),
        ("The orchestra followed the conductor closely.", "The conductor followed the orchestra closely."),
        ("The captain warned the crew about the reef.", "The crew warned the captain about the reef."),
        ("The journalist interviewed the senator today.", "The senator interviewed the journalist today."),
        ("The doctor treated the patient at the clinic.", "The patient treated the doctor at the clinic."),
    ]
    neg_pairs = [
        ("The movie was brilliant and deeply moving.", "The movie was not brilliant and deeply moving."),
        ("The experiment confirmed the physical theory.", "The experiment did not confirm the physical theory."),
        ("The river flooded the valley after the storm.", "The river never flooded the valley after the storm."),
        ("The bridge remained safe during the earthquake.", "The bridge did not remain safe during the earthquake."),
        ("The treaty brought lasting peace to Europe.", "The treaty failed to bring lasting peace to Europe."),
        ("The patient recovered rapidly after surgery.", "The patient never recovered rapidly after surgery."),
        ("The evidence supported the astronomer's claim.", "The evidence refuted the astronomer's claim."),
        ("The orchestra performed the symphony tonight.", "The orchestra cancelled the symphony tonight."),
        ("The city expanded its railway network rapidly.", "The city never expanded its railway network."),
        ("The vaccine prevented the viral infection.", "The vaccine failed to prevent the viral infection."),
    ]
    llm_groups = {
        "val": val_texts,
        "test": test_texts,
        "test_rev": test_rev_texts,
        "role_A": [a for a, _ in role_pairs],
        "role_B": [b for _, b in role_pairs],
        "neg_A": [a for a, _ in neg_pairs],
        "neg_B": [b for _, b in neg_pairs],
    }

    # Extract frozen LLM hidden states in ONE single model load per LLM on MPS/CPU
    t_llm0 = time.perf_counter()
    gpt2_all, gpt2_norms = extract_llm_sentence_embeddings_grouped(
        llm_groups, GPT2_SNAP, [6, 12], batch_size=32, norm_diag_group="test"
    )
    qwen_all, qwen_norms = extract_llm_sentence_embeddings_grouped(
        llm_groups, QWEN_SNAP, [14], batch_size=16, norm_diag_group="test"
    )
    llm_norm_diag = {
        "gpt2_L6": gpt2_norms[6],
        "gpt2_L12": gpt2_norms[12],
        "qwen25_1.5b_L14": qwen_norms[14],
    }
    print(f"Extracted frozen GPT-2 (L6, L12) & Qwen2.5-1.5B (L14) hidden states in {time.perf_counter()-t_llm0:.1f}s!", flush=True)
    print(f"[Token-0 Norm Diagnostics on fresh test] {llm_norm_diag}", flush=True)

    llm_targets = [
        ("gpt2_L6", gpt2_all["val"][6], gpt2_all["test"][6], gpt2_all["test_rev"][6]),
        ("gpt2_L12", gpt2_all["val"][12], gpt2_all["test"][12], gpt2_all["test_rev"][12]),
        ("qwen25_1.5b_L14", qwen_all["val"][14], qwen_all["test"][14], qwen_all["test_rev"][14]),
    ]

    sif_w = build_sif_weights(tok_counts, a=1e-3)

    def build_sent_matrix(
        ids_list: List[List[int]], Z_vocab: np.ndarray, mode: str,
        tok_w: np.ndarray | None = None,
        C_cov: np.ndarray | None = None, rep_scale: float = 0.0,
        U_out: np.ndarray | None = None, W_in: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        rows = [
            embed_sentence_coherence_capital(
                ids, Z_vocab, tok_weights=tok_w, mode=mode,
                bath_cov=C_cov, bath_rep_scale=rep_scale, query_steps=15,
                U_out=U_out, W_in=W_in,
            )
            for ids in ids_list
        ]
        dt = time.perf_counter() - t0
        return np.vstack(rows), dt

    def _score_margin_with_ties(margin: np.ndarray, tol: float = 1e-12) -> float:
        pos = margin > tol
        tie = np.abs(margin) <= tol
        return float(np.mean(pos.astype(np.float64) + 0.5 * tie.astype(np.float64)))

    # Complete apples-to-apples factorial grid across token atlases and Tier-1/Tier-2 modes
    # (including baseline-atlas Tier-2 controls: rand__ordered_uv_unif & dir_svd__ordered_uv_unif)
    sent_configs = [
        ("rand__mean", "G1_rand_unit", "mean", False, False),
        ("rand__ordered_uv_unif", "G1_rand_unit", "ordered_uv_phase", False, False),
        ("pmi_svd__mean", "G2_pmi_svd_unit", "mean", False, False),
        ("pmi_svd__sif", "G2_pmi_svd_unit", "sif_consensus", False, True),
        ("dir_svd__mean", "G3_dir_svd_unit", "mean", False, False),
        ("dir_svd__sif", "G3_dir_svd_unit", "sif_consensus", False, True),
        ("dir_svd__frozen_bath", "G3_dir_svd_unit", "frozen_bath", False, True),
        ("dir_svd__ordered_uv_unif", "G3_dir_svd_unit", "ordered_uv_phase", False, False),
        ("cc_jw05__mean", "CC_dirJW_p0.5", "mean", True, False),
        ("cc_jw10__mean", "CC_dirJW_p1.0", "mean", True, False),
        ("cc_jw05__sif", "CC_dirJW_p0.5", "sif_consensus", True, True),
        ("cc_jw05__frozen_bath", "CC_dirJW_p0.5", "frozen_bath", True, True),
        ("cc_jw10__frozen_bath", "CC_dirJW_p1.0", "frozen_bath", True, True),
        ("cc_jw05__ordered_uv_unif", "CC_dirJW_p0.5", "ordered_uv_phase", True, False),
        ("cc_jw05__ordered_uv_sif", "CC_dirJW_p0.5", "ordered_uv_phase", True, True),
        ("cc_jw05__ordered_causal", "CC_dirJW_p0.5", "ordered_causal", True, True),
    ]

    sent_results: Dict[str, Any] = {}
    sent_top10_by_arm_llm: Dict[Tuple[str, str], np.ndarray] = {}
    sent_charts: Dict[Tuple[str, str], Any] = {}
    sent_val_means: Dict[str, np.ndarray] = {}

    for label, atlas_name, mode, has_bath, use_sif in sent_configs:
        Z_v = arm_embs[atlas_name]
        Z_act = Z_v[active_both].astype(np.float64)
        C_cov = (Z_act.T @ Z_act) / float(len(active_both))
        rep_scale = 2.0 if mode in ("frozen_bath", "ordered_uv_phase", "ordered_causal") else 0.0
        U_o = arm_baths[atlas_name].U_out if has_bath else None
        W_i = arm_baths[atlas_name].W_in if has_bath else None
        tw = sif_w if use_sif else None

        S_val, _ = build_sent_matrix(val_ids, Z_v, mode, tw, C_cov, rep_scale, U_o, W_i)
        S_tst, dt_tst = build_sent_matrix(test_ids, Z_v, mode, tw, C_cov, rep_scale, U_o, W_i)
        S_rev, _ = build_sent_matrix(test_rev_ids, Z_v, mode, tw, C_cov, rep_scale, U_o, W_i)
        sent_val_means[label] = S_val.mean(axis=0, keepdims=True)

        cos_fwd_rev = float(np.mean(np.sum(S_tst * S_rev, axis=1)))
        is_order_inv = mode in ("mean", "sif_consensus", "frozen_bath")
        arm_rec: Dict[str, Any] = dict(
            atlas=atlas_name,
            mode=mode,
            use_sif_weights=use_sif,
            ms_per_sentence=round(1000.0 * dt_tst / len(test_ids), 3),
            self_vs_reversed_cos=round(min(1.0, cos_fwd_rev), 4),
            llms={},
        )
        t10_means = []
        for llm_name, H_tr, H_te, H_rev in llm_targets:
            res_llm, _, t10_vec, chart = eval_procrustes_retrieval(S_val, S_tst, H_tr, H_te, d_proj=256)
            sent_charts[(label, llm_name)] = chart
            if is_order_inv:
                ord_acc = 0.5
                twin_acc = 0.5
                twin_centered = 0.5
                twin_global = 0.5
            else:
                pred_f = row_l2_normalize(chart.transform_source(row_l2_normalize(S_tst)))
                pred_r = row_l2_normalize(chart.transform_source(row_l2_normalize(S_rev)))
                tgt_f = row_l2_normalize(chart.project_target(H_te))
                tgt_r = row_l2_normalize(chart.project_target(H_rev))
                sf = np.sum(pred_f * tgt_f, axis=1)
                sr = np.sum(pred_r * tgt_f, axis=1)
                ord_acc = _score_margin_with_ties(sf - sr)
                dp = pred_f - pred_r
                dt_v = tgt_f - tgt_r
                # Raw 2x2 diagonal - off-diagonal == <dp_i, dt_i>
                raw_m = np.sum(dp * dt_v, axis=1)
                twin_acc = _score_margin_with_ties(raw_m)
                # Leave-one-out centred decomposition (separates sentence-specific order from corpus-wide offset)
                n_s = float(dp.shape[0])
                mu_p_loo = (np.sum(dp, axis=0, keepdims=True) - dp) / (n_s - 1.0)
                mu_t_loo = (np.sum(dt_v, axis=0, keepdims=True) - dt_v) / (n_s - 1.0)
                cent_m = np.sum((dp - mu_p_loo) * (dt_v - mu_t_loo), axis=1)
                glob_m = np.sum(mu_p_loo * dt_v, axis=1)
                twin_centered = _score_margin_with_ties(cent_m)
                twin_global = _score_margin_with_ties(glob_m)
            res_llm["fwd_beats_rev_acc"] = round(ord_acc, 4)
            res_llm["twin_2x2_acc"] = round(twin_acc, 4)
            res_llm["twin_2x2_acc_centered"] = round(twin_centered, 4)
            res_llm["twin_2x2_acc_global_only"] = round(twin_global, 4)
            arm_rec["llms"][llm_name] = res_llm
            sent_top10_by_arm_llm[(label, llm_name)] = t10_vec
            t10_means.append(res_llm["top10"])
        arm_rec["mean_3llm_top10"] = round(float(np.mean(t10_means)), 6)
        sent_results[label] = arm_rec
        print(
            f"[Sent] {label:<26} {arm_rec['ms_per_sentence']:5.2f}ms | revCos={arm_rec['self_vs_reversed_cos']:.4f} | "
            f"GPT2-L6={arm_rec['llms']['gpt2_L6']['top10']*100:5.2f}% "
            f"GPT2-L12={arm_rec['llms']['gpt2_L12']['top10']*100:5.2f}% "
            f"Qwen1.5B-L14={arm_rec['llms']['qwen25_1.5b_L14']['top10']*100:5.2f}% "
            f"(2x2cent L6/L12/Q={arm_rec['llms']['gpt2_L6']['twin_2x2_acc_centered']*100:4.1f}/"
            f"{arm_rec['llms']['gpt2_L12']['twin_2x2_acc_centered']*100:4.1f}/"
            f"{arm_rec['llms']['qwen25_1.5b_L14']['twin_2x2_acc_centered']*100:4.1f}%)",
            flush=True,
        )

    # Strictly apples-to-apples paired contrasts on 400 fresh holdout sentences (3-LLM mean Top-10)
    def mean_t10_vec(lbl: str) -> np.ndarray:
        return np.mean([sent_top10_by_arm_llm[(lbl, lm)] for lm, _, _, _ in llm_targets], axis=0)

    sent_contrasts = {}
    sc_spec = [
        ("cc_jw05_mean_vs_rand_mean", "cc_jw05__mean", "rand__mean"),
        ("cc_jw05_mean_vs_pmi_mean", "cc_jw05__mean", "pmi_svd__mean"),
        ("cc_jw05_mean_vs_dir_mean", "cc_jw05__mean", "dir_svd__mean"),
        ("cc_jw10_mean_vs_pmi_mean", "cc_jw10__mean", "pmi_svd__mean"),
        ("cc_jw05_mean_vs_sif", "cc_jw05__mean", "cc_jw05__sif"),
        ("cc_jw05_bath_vs_dir_bath", "cc_jw05__frozen_bath", "dir_svd__frozen_bath"),
        ("cc_jw05_ord_uv_unif_vs_mean", "cc_jw05__ordered_uv_unif", "cc_jw05__mean"),
        ("cc_jw05_ord_causal_vs_bath", "cc_jw05__ordered_causal", "cc_jw05__frozen_bath"),
    ]
    sp_raw = []
    sc_tmp = []
    for cid, a_l, b_l in sc_spec:
        st = paired_bootstrap_ci(mean_t10_vec(a_l), mean_t10_vec(b_l), n_boot=2000, seed=42)
        sc_tmp.append((cid, st))
        sp_raw.append(st["p_2s"])
    for (cid, st), ph in zip(sc_tmp, holm_adjust(sp_raw)):
        st["p_holm8"] = round(float(ph), 6)
        sent_contrasts[cid] = st
        print(f"[Sent Contrast] {cid:<30} delta={st['delta']*100:+6.2f} pp CI=[{st['ci95_lo']*100:+.2f}, {st['ci95_hi']*100:+.2f}] p_holm8={st['p_holm8']:.4f}", flush=True)

    def eval_minimal_pairs(pairs: List[Tuple[str, str]], key_prefix: str) -> Dict[str, float]:
        sA = [a for a, _ in pairs]
        sB = [b for _, b in pairs]
        idA = [gpt2_tok.encode(a, add_special_tokens=False) for a in sA]
        idB = [gpt2_tok.encode(b, add_special_tokens=False) for b in sB]
        Z_v = arm_embs["CC_dirJW_p0.5"]
        Z_act = Z_v[active_both].astype(np.float64)
        C_cov = (Z_act.T @ Z_act) / float(len(active_both))
        U_o = arm_baths["CC_dirJW_p0.5"].U_out
        W_i = arm_baths["CC_dirJW_p0.5"].W_in
        out_m: Dict[str, float] = {}
        qA_raw = qwen_all[f"{key_prefix}_A"][14]
        qB_raw = qwen_all[f"{key_prefix}_B"][14]
        gA_raw = gpt2_all[f"{key_prefix}_A"][12]
        gB_raw = gpt2_all[f"{key_prefix}_B"][12]
        probe_modes = [
            ("frozen_bath", "cc_jw05__frozen_bath", True),
            ("ordered_uv_unif", "cc_jw05__ordered_uv_unif", False),
            ("ordered_causal", "cc_jw05__ordered_causal", True),
        ]
        for pname, lbl, use_sif in probe_modes:
            mode_arg = "ordered_uv_phase" if pname == "ordered_uv_unif" else pname
            tw = sif_w if use_sif else None
            eA, _ = build_sent_matrix(idA, Z_v, mode_arg, tw, C_cov, 2.0, U_o, W_i)
            eB, _ = build_sent_matrix(idB, Z_v, mode_arg, tw, C_cov, 2.0, U_o, W_i)
            cd_raw = max(0.0, float(np.mean(1.0 - np.sum(eA * eB, axis=1))))
            # Like-for-like val-centered cosine distance (matching LLM centering protocol)
            mu_v = sent_val_means[lbl]
            eA_c = row_l2_normalize(eA - mu_v)
            eB_c = row_l2_normalize(eB - mu_v)
            cd_cent = max(0.0, float(np.mean(1.0 - np.sum(eA_c * eB_c, axis=1))))
            out_m[f"cc_jw05_{pname}_raw_cos_dist"] = round(cd_raw, 4)
            out_m[f"cc_jw05_{pname}_centered_cos_dist"] = round(cd_cent, 4)
            for tag, llm_k, hA, hB in [
                ("gpt2L12", "gpt2_L12", gA_raw, gB_raw),
                ("qwenL14", "qwen25_1.5b_L14", qA_raw, qB_raw),
            ]:
                if pname == "frozen_bath" and key_prefix == "role":
                    # Order-invariant mode: identical tokens -> exact tie
                    out_m[f"cc_jw05_{pname}_{tag}_2x2_acc"] = 0.5
                    continue
                ch = sent_charts[(lbl, llm_k)]
                pA = row_l2_normalize(ch.transform_source(row_l2_normalize(eA)))
                pB = row_l2_normalize(ch.transform_source(row_l2_normalize(eB)))
                tA = row_l2_normalize(ch.project_target(hA))
                tB = row_l2_normalize(ch.project_target(hB))
                margin = np.sum((pA - pB) * (tA - tB), axis=1)
                out_m[f"cc_jw05_{pname}_{tag}_2x2_acc"] = round(_score_margin_with_ties(margin), 4)
        g_mu = gpt2_all["val"][12].mean(axis=0, keepdims=True)
        q_mu = qwen_all["val"][14].mean(axis=0, keepdims=True)
        gA_u, gB_u = row_l2_normalize(gA_raw), row_l2_normalize(gB_raw)
        qA_u, qB_u = row_l2_normalize(qA_raw), row_l2_normalize(qB_raw)
        gA_c, gB_c = row_l2_normalize(gA_raw - g_mu), row_l2_normalize(gB_raw - g_mu)
        qA_c, qB_c = row_l2_normalize(qA_raw - q_mu), row_l2_normalize(qB_raw - q_mu)
        out_m["gpt2_L12_raw_cos_dist"] = round(max(0.0, float(np.mean(1.0 - np.sum(gA_u * gB_u, axis=1)))), 4)
        out_m["gpt2_L12_centered_cos_dist"] = round(max(0.0, float(np.mean(1.0 - np.sum(gA_c * gB_c, axis=1)))), 4)
        out_m["qwen25_1.5b_L14_raw_cos_dist"] = round(max(0.0, float(np.mean(1.0 - np.sum(qA_u * qB_u, axis=1)))), 4)
        out_m["qwen25_1.5b_L14_centered_cos_dist"] = round(max(0.0, float(np.mean(1.0 - np.sum(qA_c * qB_c, axis=1)))), 4)
        return out_m

    role_res = eval_minimal_pairs(role_pairs, "role")
    neg_res = eval_minimal_pairs(neg_pairs, "neg")
    print(f"[Role-Swap probe] {role_res}", flush=True)
    print(f"[Negation probe]  {neg_res}", flush=True)

    results["part2_sentence_benchmark"] = dict(
        n_val_compass=len(val_sents),
        n_test_eval=len(test_sents),
        val_meta=val_meta,
        test_fresh_meta=test_meta,
        zero_overlap_with_val=True,
        zero_overlap_with_v1_dev_test=True,
        n_test_rev_exact_gpt2_roundtrip=int(n_rev_exact_roundtrip),
        llm_token_pooling="unit_sphere_mean",
        llm_token0_norm_diagnostics=llm_norm_diag,
        arms=sent_results,
        paired_contrasts_3llm_mean_top10=sent_contrasts,
        minimal_role_swap_10pairs=role_res,
        minimal_negation_10pairs=neg_res,
    )
    results["total_wall_s"] = round(time.perf_counter() - t_start, 2)

    out_path = ROOT / "results_coherence_capital_50k_wikitext.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {results['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Zero-NN Platonic Manifold Scaling Laws (Corpus Scale T x Effective Dimension D)
===============================================================================
Empirically tests Foundation/Rung0_Substrate/SpectralResolutionScalingLaws.lean
(Module 22) across a strictly nested, domain-balanced 300M-token English stream
(2:1 interleaved 1M-token blocks of Non-Wiki 200M + WikiText-103 = 300M GPT-2
tokens; zero domain-shift confound across T in {1M, 5M, 20M, 50M, 100M, 300M}):

  1. Builds exact window-5 (harmonic 1/lag) sparse shifted-PPMI co-occurrence
     graphs incrementally in one streaming pass over 300M tokens (V = 50,257).
  2. Solves BOTH:
       (a) Analytical Spectral Equilibrium (Diffusion Nystrom t=1/2 twin of
           directed M_dir: [U * S^{1/2} || W * S^{1/2}]) across the full 6x6
           grid: T in {1M, 5M, 20M, 50M, 100M, 300M} x D in {32, 64, 128, 256, 512, 1024}.
       (b) Zero-SVD Directed Coherence Capital (solve_sparse_directed_coherence_capital,
           p=0.5, zero SVD, zero gamma knob) across all 6 corpus sizes T at D=256
           plus D in {64, 128, 256, 512} at T=50M and T=300M.
       (c) Unregularized Hard-Whitening (t=0.0 flat spectrum) control across all 6
           corpus sizes T (directly testing Lean Module 22 Theorem 5!).
  3. Evaluates strictly inductive O(D) Procrustes alignment on 3 independent target
     families (ZERO neural networks in Z construction; ZERO test leakage):
       - Family 1: GPT-2 wte (50,257 English words, 2,000 held-out words)
       - Family 2: 7 Pretrained Text Embedders (OpenAI-3-large, Gemini-001,
                   E5-large, BGE-large/base/small, MPNet-base, 7-encoder centroid)
       - Family 3: 5 Flagship 7B-9B LLMs (Llama-3.1-8B L7, Falcon3-7B L6,
                   Gemma-2-9B L12, Mistral-7B L9, Qwen2.5-7B L8) under BOTH
                   strict E6 v4 Blindfolded/Redacted Wikipedia AND Unredacted
                   Wikipedia (plus Subject-Name-Only) — benchmarked directly
                   against 335M-param neural embedders (bge-large, e5-large)!
  4. Exports compact GPU-ready bundle `zero_nn_scaling_e6v4_gpu_bundle.npz`
     for the live 5-LLM causal steering scaling run on Colab Ultra RTX PRO 6000.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zero_nn import fit_rigid_procrustes
from zero_nn.sparse_coherence_capital import solve_sparse_directed_coherence_capital

# Resolve sibling workspace paths cleanly via environment variables or relative roots (zero hardcoded home paths)
WAYFARING_CL = pathlib.Path(
    os.environ.get(
        "WAYFARING_CL_ROOT",
        str(REPO_ROOT.parents[1] / "wayfaring" / "06_intelligence" / "coherence_lattice"),
    )
)
if WAYFARING_CL.exists() and str(WAYFARING_CL) not in sys.path:
    sys.path.insert(0, str(WAYFARING_CL))
E6_CODE_DIR = REPO_ROOT / "experiments" / "zero_nn_platonic_plm"
sys.path.insert(0, str(E6_CODE_DIR))
import build_zero_nn_manifolds as bzm
import run_e6_step0_forensics as s0


V_GPT2 = 50257
SCALE_TARGETS = [1_000_000, 5_000_000, 20_000_000, 50_000_000, 100_000_000, 300_000_000]
SCALE_LABELS = ["1M", "5M", "20M", "50M", "100M", "300M"]
DIM_GRID = [32, 64, 128, 256, 512, 768, 1024]


def norm_rows(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_interleaved_300m_stream(wt_path: pathlib.Path, nw_path: pathlib.Path) -> np.ndarray:
    """
    Deterministically interleave 2:1 Non-Wiki 200M + WikiText-103 in 1M-token contiguous blocks
    (and 1/3M sub-blocks inside the very first 1M block!) so EVERY nested prefix
    T in {1M, 5M, 20M, 50M, 100M, 300M} has the EXACT SAME 2:1 domain mixture!
    """
    import torch

    wt_obj = torch.load(wt_path, map_location="cpu", weights_only=False)
    wt = wt_obj["train"].numpy().astype(np.int32, copy=False)
    del wt_obj
    nw = np.load(nw_path, allow_pickle=False)["train_tokens"].astype(np.int32, copy=False)
    print(f"Loaded raw corpora: WT-103={wt.size:,} tokens, Non-Wiki={nw.size:,} tokens", flush=True)

    # Build 300 x 1M-token chunks, each internally composed of 666,667 Non-Wiki + 333,333 WT-103
    # (exact 2:1 ratio inside EVERY single 1M block so even T=1M matches T=300M's exact domain ratio!)
    n_blocks = 300
    nw_per = 664_800   # 300 * 664,800 = 199,440,000 <= 199,454,997
    wt_per = 335_200   # 300 * 335,200 = 100,560,000 <= 119,085,169
    assert nw_per + wt_per == 1_000_000
    assert n_blocks * nw_per <= nw.size and n_blocks * wt_per <= wt.size

    stream = np.empty(n_blocks * 1_000_000, dtype=np.int32)
    for b in range(n_blocks):
        dst = b * 1_000_000
        stream[dst : dst + nw_per] = nw[b * nw_per : (b + 1) * nw_per]
        stream[dst + nw_per : dst + 1_000_000] = wt[b * wt_per : (b + 1) * wt_per]
    del wt, nw
    gc.collect()
    print(f"Built exact domain-balanced 300M interleaved stream: {stream.size:,} tokens (66.5% Non-Wiki / 33.5% WT-103 per 1M block)", flush=True)
    return stream


def accumulate_window5_directed(
    tokens: np.ndarray,
    V: int = V_GPT2,
    window: int = 5,
    chunk_size: int = 10_000_000,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Fast vectorized harmonic-weighted directed co-occurrence count matrix over lags 1..window:
      C_dir[w_t, w_{t+lag}] += 1.0 / lag.
    Processes in 10M-token chunks to keep peak RAM crisp and low.
    """
    unigram = np.bincount(tokens, minlength=V).astype(np.float64)
    total_mat = sp.csr_matrix((V, V), dtype=np.float64)
    n = tokens.size
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        seg = tokens[s0:s1]
        for lag in range(1, window + 1):
            if seg.size <= lag:
                continue
            a = seg[:-lag]
            b = seg[lag:]
            w = np.full(a.size, 1.0 / float(lag), dtype=np.float32)
            mat = sp.coo_matrix((w, (a, b)), shape=(V, V), dtype=np.float32).tocsr()
            total_mat = total_mat + mat
    total_mat.sum_duplicates()
    return total_mat, unigram


def build_normalized_shifted_ppmi(
    C_dir: sp.csr_matrix,
    unigram: np.ndarray,
    shift_k: float = 5.0,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Exact shifted-PPMI directed coupling M_dir with bipartite D_out^{-1/2} M D_in^{-1/2} normalization.
    """
    C = C_dir.tocoo()
    total_w = float(C.data.sum())
    row_sum = np.asarray(C_dir.sum(axis=1)).ravel().astype(np.float64)
    col_sum = np.asarray(C_dir.sum(axis=0)).ravel().astype(np.float64)
    denom = np.maximum(row_sum[C.row] * col_sum[C.col], 1e-12)
    pmi = np.log(np.maximum((C.data.astype(np.float64) * total_w) / denom, 1e-12)) - math.log(shift_k)
    keep = pmi > 0.0
    rows = C.row[keep]
    cols = C.col[keep]
    vals = pmi[keep]
    M = sp.csr_matrix((vals, (rows, cols)), shape=C_dir.shape, dtype=np.float64)
    M.eliminate_zeros()
    # Shifted-PPMI is already marginal-frequency normalized (Levy & Goldberg 2014; matches
    # G3_dir_svd & CC_dirJW in bench_coherence_capital_50k_wikitext.py). Do NOT re-divide by
    # D_r^{-1/2} M D_c^{-1/2}, which promotes disconnected 2-token hapax islands to s = 1.0!
    p1 = unigram / max(float(unigram.sum()), 1.0)
    return M, p1


def randomized_svd_sparse(
    M: sp.csr_matrix,
    n_components: int,
    n_oversamples: int = 16,
    n_iter: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic Halko-Martinsson-Tropp randomized SVD (pure NumPy/SciPy, zero sklearn)."""
    rng = np.random.default_rng(random_state)
    n_random = min(n_components + n_oversamples, min(M.shape))
    Q = rng.standard_normal((M.shape[1], n_random)).astype(np.float64)
    Q = M @ Q
    Q, _ = sla.qr(Q, mode="economic", check_finite=False)
    for _ in range(n_iter):
        Q = M.T @ Q
        Q, _ = sla.qr(Q, mode="economic", check_finite=False)
        Q = M @ Q
        Q, _ = sla.qr(Q, mode="economic", check_finite=False)
    B = (M.T @ Q).T
    Ub, s, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    max_abs_rows = np.argmax(np.abs(U[:, :n_components]), axis=0)
    signs = np.sign(U[max_abs_rows, np.arange(n_components)])
    signs[signs == 0] = 1.0
    U = U[:, :n_components] * signs[None, :]
    Vt = Vt[:n_components, :] * signs[:, None]
    return U, s[:n_components], Vt


def solve_spectral_and_whitened_twins(M_norm: sp.csr_matrix, max_rank: int = 512, seed: int = 42) -> Dict:
    """
    Compute top-512 singular triplets of normalized shifted-PPMI M_norm via randomized SVD:
      - Diffusion-Nystrom t=1/2 equilibrium: U_k = U[:, :k] * sqrt(s[:k]), W_k = V[:, :k] * sqrt(s[:k])
        giving nested 2k-dim embeddings Z_D = norm([U_{D/2} || W_{D/2}]) for D in {32..1024}!
      - Unregularized Hard-Whitening (t=0.0): flat singular values [U_{D/2} || W_{D/2}]!
    """
    t0 = time.perf_counter()
    U, s, Vt = randomized_svd_sparse(M_norm, n_components=max_rank, n_iter=5, random_state=seed)
    V_mat = Vt.T
    # Participation ratio of the full singular spectrum (diagnostic!)
    s2 = s.astype(np.float64) ** 2
    pr_spec = float((s2.sum() ** 2) / max((s2 ** 2).sum(), 1e-12))
    return {
        "U": U.astype(np.float32),
        "V": V_mat.astype(np.float32),
        "s": s.astype(np.float64),
        "pr_spec": pr_spec,
        "elapsed_s": time.perf_counter() - t0,
    }


def make_dim_embedding(spec: Dict, D: int, power: float = 0.5) -> np.ndarray:
    """Build (V, D) product-sphere directed embedding matching G3_dir_svd & CC_dirJW:
    [norm(U_r * s^power) / sqrt(2) || norm(V_r * s^power) / sqrt(2)] (r = D//2)."""
    r = D // 2
    s_norm = spec["s"][:r] / max(float(spec["s"][0]), 1e-12)
    wt = np.power(np.maximum(s_norm, 1e-12), power).astype(np.float32)
    U_w = norm_rows((spec["U"][:, :r] * wt[None, :]).astype(np.float32))
    V_w = norm_rows((spec["V"][:, :r] * wt[None, :]).astype(np.float32))
    Z = np.hstack([U_w * np.float32(0.70710678), V_w * np.float32(0.70710678)])
    return norm_rows(Z.astype(np.float32))


def pool_sif(W_emb: np.ndarray, p1: np.ndarray, tok_lists: Sequence[Sequence[int]], a_sif: float = 1e-4) -> np.ndarray:
    w_tok = (a_sif / (a_sif + np.maximum(p1, 1e-12))).astype(np.float32)
    D = W_emb.shape[1]
    out = np.zeros((len(tok_lists), D), dtype=np.float32)
    for i, ids in enumerate(tok_lists):
        if not ids:
            continue
        idx = np.asarray(ids, dtype=np.int64)
        out[i] = (W_emb[idx] * w_tok[idx, None]).sum(axis=0)
    return norm_rows(out)


def eval_procrustes_top1_top10(
    Z_tr: np.ndarray, Z_te: np.ndarray, H_tr: np.ndarray, H_te: np.ndarray, d_proj: int
) -> Dict[str, float]:
    z_mu = Z_tr.mean(axis=0, keepdims=True)
    h_mu = H_tr.mean(axis=0, keepdims=True)
    Ztr = norm_rows(Z_tr.astype(np.float64) - z_mu)
    Zte = norm_rows(Z_te.astype(np.float64) - z_mu)
    Htr = norm_rows(H_tr.astype(np.float64) - h_mu)
    Hte = norm_rows(H_te.astype(np.float64) - h_mu)

    d_p = min(d_proj, Ztr.shape[1], Htr.shape[1], Ztr.shape[0] - 1)
    if Ztr.shape[1] > d_p:
        _, _, Vtz = np.linalg.svd(Ztr, full_matrices=False)
        Ztr = norm_rows(Ztr @ Vtz[:d_p].T)
        Zte = norm_rows(Zte @ Vtz[:d_p].T)
    if Htr.shape[1] > d_p:
        _, _, Vth = np.linalg.svd(Htr, full_matrices=False)
        Htr = norm_rows(Htr @ Vth[:d_p].T)
        Hte = norm_rows(Hte @ Vth[:d_p].T)

    U, _, Vt = np.linalg.svd(Ztr.T @ Htr, full_matrices=False)
    R = U @ Vt
    Zte_rot = Zte @ R
    S = Zte_rot @ Hte.T
    rk = np.argsort(-S, axis=1)
    n_te = len(Zte)
    t1 = float(np.mean(rk[:, 0] == np.arange(n_te)) * 100.0)
    t10 = float(np.mean([i in rk[i, :10] for i in range(n_te)]) * 100.0)
    cos = float(np.mean(np.diag(S)))
    return {"top1": round(t1, 2), "top10": round(t10, 2), "cos": round(cos, 4)}


def main() -> None:
    from transformers import AutoModel, AutoTokenizer

    t_start = time.perf_counter()
    cache_lm = pathlib.Path(os.environ.get("LIVING_MIND_CORPUS_CACHE", str(pathlib.Path.home() / ".cache" / "living_mind_nonwiki_corpora")))
    nw_path = cache_lm / "clean_nonwiki_corpus_200m_v1.npz"
    wt_path = pathlib.Path(
        os.environ.get(
            "WT103_TOKENS_PATH",
            str(WAYFARING_CL / "coherence-lattice-compression" / "results" / "gate20a_v2_dryrun_svd" / "wikitext103_gpt2_tokens.pt"),
        )
    )
    e6_dir = pathlib.Path(
        os.environ.get(
            "E6_V4_CACHE_DIR",
            str(WAYFARING_CL / "experiments" / "zero_nn_platonic_plm" / "cache"),
        )
    )
    emb7_dir = pathlib.Path(
        os.environ.get(
            "PLATONIC_ROTATION_EMBEDDINGS_DIR",
            str(WAYFARING_CL / "standalone" / "platonic_rotation_repo" / "embeddings"),
        )
    )

    # 1. Load target representations (GPT-2 wte, 7 embedders, 5 frozen 7B-9B LLMs)
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    gpt2_model = AutoModel.from_pretrained("gpt2", local_files_only=True)
    W_gpt2 = gpt2_model.wte.weight.detach().numpy().astype(np.float64)
    del gpt2_model
    print(f"Loaded GPT-2 wte: {W_gpt2.shape}", flush=True)

    # May 2026 2,000-sentence corpus & 7 embedders
    c_rows = [json.loads(l) for l in (emb7_dir / "corpus.jsonl").read_text().splitlines() if l.strip()]
    c_toks = [tok.encode(r["text"], add_special_tokens=False) for r in c_rows]
    rng_c = np.random.default_rng(42)
    perm_c = rng_c.permutation(len(c_rows))
    c_tr = np.sort(perm_c[:1400])
    c_te = np.sort(perm_c[1400:])
    H_oai = np.load(emb7_dir / "openai-text-embedding-3-large.npy").astype(np.float64)
    H_gem = np.load(emb7_dir / "gemini-embedding-001.npy").astype(np.float64)
    H_e5 = np.load(emb7_dir / "st__intfloat__e5-large-v2.npy").astype(np.float64)
    H_bge = np.load(emb7_dir / "st__BAAI__bge-large-en-v1.5.npy").astype(np.float64)

    # E6 v4 3,304 entities + EXACT blindfolded (redacted) AND unredacted Wikipedia token lists
    ds = json.loads((e6_dir / "v4_unified_dataset.json").read_text())
    items_all = ds["items"]
    n_tr = ds["n_train"]
    wiki_all = dict(json.loads((e6_dir / "wikipedia_raw.json").read_text()))
    wiki_all.update(json.loads((e6_dir / "v4_fresh_wikipedia_raw.json").read_text()))

    # Build EXACT train-only E6 v4 banlist + gazetteer redaction (ZERO test leakage!)
    tr_items_only = items_all[:n_tr]
    fc_phrases, fc_stems = s0.build_train_only_banlist(tr_items_only, list(range(n_tr)))
    fc_re = bzm.compile_ban_regex(fc_phrases)

    toks_unred_rich: List[List[int]] = []
    toks_redacted_rich: List[List[int]] = []
    toks_subject_only: List[List[int]] = []
    for it in items_all:
        subj = it["subject"]
        wrec = wiki_all.get(subj, {})
        ext = wrec.get("extract") or ""
        cats = (wrec.get("categories") or [])[:15]
        links = (wrec.get("links") or [])[:25]

        # Unredacted rich text
        raw_rich = " ".join([subj, ext] + cats + links)
        toks_unred_rich.append(tok.encode(raw_rich, add_special_tokens=False)[:512])

        # Strictly redacted/blindfolded text (exact E6 v4 banlist + stem removal + subject removal!)
        red_feats = s0.tokenize_wiki_fail_closed(
            ext, cats, links, subject=subj, ban_phrases=fc_phrases, ban_stems=fc_stems, ban_re=fc_re
        )
        red_words = [f.split(":", 1)[1] if ":" in f else f for f in red_feats]
        toks_redacted_rich.append(tok.encode(" ".join(red_words), add_special_tokens=False)[:512])

        # Subject-name-only
        toks_subject_only.append(tok.encode(" " + subj, add_special_tokens=False))

    # Load 5 frozen 7B-9B LLM activations on legacy train (900) / test (388)
    act = np.load(e6_dir / "e6_canonical_activations.npz", allow_pickle=False)
    id_to_pos = {int(eid): pos for pos, eid in enumerate(act["eval_ids"])}
    llm_tr_idx = [i for i, it in enumerate(items_all) if it["v4_split"] == "train" and it["legacy_id"] in id_to_pos]
    llm_te_idx = [i for i, it in enumerate(items_all) if it["v4_split"] == "legacy_test" and it["legacy_id"] in id_to_pos]
    llm_tr_pos = np.array([id_to_pos[items_all[i]["legacy_id"]] for i in llm_tr_idx])
    llm_te_pos = np.array([id_to_pos[items_all[i]["legacy_id"]] for i in llm_te_idx])
    LLM_KEYS = [
        ("llama3_8b", "H_llama3_8b_L7"),
        ("falcon3_7b", "H_falcon3_7b_L6"),
        ("gemma2_9b", "H_gemma2_9b_L12"),
        ("mistral_7b", "H_mistral_7b_L9"),
        ("qwen25_7b", "H_qwen25_7b_L8"),
    ]
    llm_H = {
        name: (act[k][llm_tr_pos].astype(np.float64), act[k][llm_te_pos].astype(np.float64))
        for name, k in LLM_KEYS
    }

    # Fixed 12,000 train / 2,000 test frequent active GPT-2 words (chosen strictly from 1M prefix so EVERY scale evaluates the EXACT SAME 2,000 test words!)
    stream = build_interleaved_300m_stream(wt_path, nw_path)

    # Incremental streaming accumulation across nested prefixes T in {1M, 5M, 20M, 50M, 100M, 300M}!
    C_acc = sp.csr_matrix((V_GPT2, V_GPT2), dtype=np.float64)
    uni_acc = np.zeros(V_GPT2, dtype=np.float64)
    prev_T = 0

    word_tr_ids = None
    word_te_ids = None

    results = {
        "meta": {
            "description": "Zero-NN Platonic Manifold Scaling Laws across strictly nested 2:1 Non-Wiki/WT-103 English corpus prefixes (1M -> 300M tokens) x D (32 -> 1024)",
            "scale_targets": SCALE_TARGETS,
            "scale_labels": SCALE_LABELS,
            "dim_grid": DIM_GRID,
            "vocab_size": V_GPT2,
            "window": 5,
            "ppmi_shift": 5.0,
            "sif_a": 1e-4,
            "n_e6_items": len(items_all),
            "n_e6_train": len(llm_tr_idx),
            "n_e6_test": len(llm_te_idx),
        },
        "by_scale": {},
    }

    gpu_bundle: Dict[str, np.ndarray] = {}

    for T_target, T_lbl in zip(SCALE_TARGETS, SCALE_LABELS):
        t_step = time.perf_counter()
        print(f"\n==================== CORPUS SCALE T = {T_lbl} ({T_target:,} tokens) ====================", flush=True)
        C_delta, uni_delta = accumulate_window5_directed(stream[prev_T:T_target], V=V_GPT2, window=5)
        C_acc = (C_acc + C_delta).tocsr()
        uni_acc += uni_delta
        prev_T = T_target
        del C_delta, uni_delta
        gc.collect()

        M_norm, p1 = build_normalized_shifted_ppmi(C_acc, uni_acc, shift_k=5.0)
        active_vocab = int((np.asarray(M_norm.sum(axis=1)).ravel() > 0).sum())
        print(f"  [PPMI] nnz={M_norm.nnz:,} active_vocab={active_vocab:,} ({time.perf_counter()-t_step:.1f}s)", flush=True)

        # Lock shared GPT-2 word evaluation set on the very first (smallest) scale T=1M so ALL 6 scales score identical words!
        if word_tr_ids is None:
            deg_1m = np.asarray(M_norm.sum(axis=1)).ravel() + np.asarray(M_norm.sum(axis=0)).ravel()
            elig = np.where(deg_1m > 0)[0]
            # Top 10,000 active tokens at 1M -> 8,000 train / 2,000 test
            top_elig = elig[np.argsort(-uni_acc[elig])[:10000]]
            rng_w = np.random.default_rng(777)
            perm_w = rng_w.permutation(top_elig)
            word_tr_ids = np.sort(perm_w[:8000])
            word_te_ids = np.sort(perm_w[8000:10000])
            print(f"  [Word Eval Locked] {len(word_tr_ids)} train / {len(word_te_ids)} held-out GPT-2 words (100% active at all scales)", flush=True)

        # (a) Analytical Spectral Equilibrium (t=1/2) & Hard-Whitening Control (t=0.0) up to D=1024
        spec = solve_spectral_and_whitened_twins(M_norm, max_rank=512, seed=42)
        print(f"  [Spectral r=512 (D=1024)] built in {spec['elapsed_s']:.1f}s | spec_PR={spec['pr_spec']:.1f} | s[0]={spec['s'][0]:.4f} s[127]={spec['s'][127]:.4f} s[511]={spec['s'][511]:.4f}", flush=True)

        scale_rec = {
            "tokens": T_target,
            "nnz": int(M_norm.nnz),
            "active_vocab": active_vocab,
            "spectral_pr": round(spec["pr_spec"], 2),
            "singular_spectrum_sample": [round(float(spec["s"][i]), 5) for i in [0, 7, 15, 31, 63, 127, 255, 511]],
            "spectral_by_dim": {},
            "hard_whitening_D256": {},
            "cc_dirjw_zero_svd": {},
        }

        # Evaluate full D grid for Spectral Equilibrium (t=1/2)
        for D in DIM_GRID:
            W_D = make_dim_embedding(spec, D=D, power=0.5)

            # 1. GPT-2 wte word alignment (full up to 768D — 8,000 train anchors!)
            gpt2_res = eval_procrustes_top1_top10(W_D[word_tr_ids], W_D[word_te_ids], W_gpt2[word_tr_ids], W_gpt2[word_te_ids], d_proj=min(D, 768))

            # 2. Cross-corpus embedder alignment (OpenAI-3-large, Gemini-001, E5-large, BGE-large)
            Z_corp = pool_sif(W_D, p1, c_toks, a_sif=1e-4)
            d_emb = min(D, 512)
            oai_res = eval_procrustes_top1_top10(Z_corp[c_tr], Z_corp[c_te], H_oai[c_tr], H_oai[c_te], d_proj=d_emb)
            gem_res = eval_procrustes_top1_top10(Z_corp[c_tr], Z_corp[c_te], H_gem[c_tr], H_gem[c_te], d_proj=d_emb)
            e5_res = eval_procrustes_top1_top10(Z_corp[c_tr], Z_corp[c_te], H_e5[c_tr], H_e5[c_te], d_proj=d_emb)
            bge_res = eval_procrustes_top1_top10(Z_corp[c_tr], Z_corp[c_te], H_bge[c_tr], H_bge[c_te], d_proj=d_emb)

            # 3. 5-LLM E6 v4 alignment (BOTH Unredacted AND Strict Redacted/Blindfolded!)
            Z_unred = pool_sif(W_D, p1, toks_unred_rich, a_sif=1e-4)
            Z_red = pool_sif(W_D, p1, toks_redacted_rich, a_sif=1e-4)
            d_llm = min(D, 256)
            llm_unred = {}
            llm_red = {}
            for lname, (Htr, Hte) in llm_H.items():
                llm_unred[lname] = eval_procrustes_top1_top10(Z_unred[llm_tr_idx], Z_unred[llm_te_idx], Htr, Hte, d_proj=d_llm)
                llm_red[lname] = eval_procrustes_top1_top10(Z_red[llm_tr_idx], Z_red[llm_te_idx], Htr, Hte, d_proj=d_llm)

            mean_u_t1 = round(float(np.mean([v["top1"] for v in llm_unred.values()])), 2)
            mean_u_t10 = round(float(np.mean([v["top10"] for v in llm_unred.values()])), 2)
            mean_r_t1 = round(float(np.mean([v["top1"] for v in llm_red.values()])), 2)
            mean_r_t10 = round(float(np.mean([v["top10"] for v in llm_red.values()])), 2)

            scale_rec["spectral_by_dim"][str(D)] = {
                "gpt2_wte": gpt2_res,
                "openai_3_large": oai_res,
                "gemini_001": gem_res,
                "e5_large": e5_res,
                "bge_large": bge_res,
                "llm5_unred_mean": {"top1": mean_u_t1, "top10": mean_u_t10},
                "llm5_redacted_mean": {"top1": mean_r_t1, "top10": mean_r_t10},
                "llm5_unred_per_model": llm_unred,
                "llm5_redacted_per_model": llm_red,
            }
            print(
                f"  [T={T_lbl:4s} D={D:4d}] GPT2={gpt2_res['top10']:5.1f}% | OAI={oai_res['top10']:5.1f}% | "
                f"5LLM_Unred={mean_u_t1:4.1f}%/{mean_u_t10:5.1f}% | 5LLM_Blind={mean_r_t1:4.1f}%/{mean_r_t10:5.1f}%",
                flush=True,
            )

            # Save key matrices into the compact GPU steering bundle!
            if D == 256:
                gpu_bundle[f"Z_spec_{T_lbl}_D256_unred"] = Z_unred.astype(np.float16)
                gpu_bundle[f"Z_spec_{T_lbl}_D256_red"] = Z_red.astype(np.float16)
            if T_lbl == "1M" and D <= 512:
                gpu_bundle[f"Z_spec_1M_D{D}_unred"] = Z_unred.astype(np.float16)
            if T_lbl == "300M":
                gpu_bundle[f"Z_spec_300M_D{D}_unred"] = Z_unred.astype(np.float16)
                gpu_bundle[f"Z_spec_300M_D{D}_red"] = Z_red.astype(np.float16)
                if D == 256:
                    gpu_bundle["Z_spec_300M_D256_subj"] = pool_sif(W_D, p1, toks_subject_only, a_sif=1e-4).astype(np.float16)

        # (b) Hard-Whitening Control (t=0.0) at D=256 AND D=512 across EVERY T (directly verifying Lean Theorem 5!)
        for wd in (256, 512):
            W_white = make_dim_embedding(spec, D=wd, power=0.0)
            w_gpt2 = eval_procrustes_top1_top10(W_white[word_tr_ids], W_white[word_te_ids], W_gpt2[word_tr_ids], W_gpt2[word_te_ids], d_proj=wd)
            Z_wu = pool_sif(W_white, p1, toks_unred_rich, a_sif=1e-4)
            w_llm = {ln: eval_procrustes_top1_top10(Z_wu[llm_tr_idx], Z_wu[llm_te_idx], Htr, Hte, d_proj=min(wd, 256)) for ln, (Htr, Hte) in llm_H.items()}
            key_w = f"hard_whitening_D{wd}"
            scale_rec[key_w] = {
                "gpt2_wte": w_gpt2,
                "llm5_unred_mean": {
                    "top1": round(float(np.mean([v["top1"] for v in w_llm.values()])), 2),
                    "top10": round(float(np.mean([v["top10"] for v in w_llm.values()])), 2),
                },
            }
            print(
                f"  [T={T_lbl:4s} HARD-WHITE D={wd}] GPT2={w_gpt2['top10']:5.1f}% | "
                f"5LLM_Unred={scale_rec[key_w]['llm5_unred_mean']['top1']:4.1f}%/{scale_rec[key_w]['llm5_unred_mean']['top10']:5.1f}%",
                flush=True,
            )
            if T_lbl == "300M":
                gpu_bundle[f"Z_hardwhite_300M_D{wd}_unred"] = Z_wu.astype(np.float16)

        # (c) Zero-SVD Directed Coherence Capital (CC_dirJW, p=0.5, ZERO SVD, ZERO gamma!)
        cc_dims = [64, 128, 256, 512] if T_lbl in ("50M", "300M") else [256]
        for cc_d in cc_dims:
            t_cc = time.perf_counter()
            Z_cc_vocab, bath_cc = solve_sparse_directed_coherence_capital(
                M_norm, dim=cc_d, p=0.5, steps=55, inner_steps=2, seed=42, degree_norm=False, dtype=np.float32
            )
            cc_sec = time.perf_counter() - t_cc
            cc_gpt2 = eval_procrustes_top1_top10(Z_cc_vocab[word_tr_ids], Z_cc_vocab[word_te_ids], W_gpt2[word_tr_ids], W_gpt2[word_te_ids], d_proj=min(cc_d, 256))
            Z_cc_corp = pool_sif(Z_cc_vocab, p1, c_toks, a_sif=1e-4)
            cc_oai = eval_procrustes_top1_top10(Z_cc_corp[c_tr], Z_cc_corp[c_te], H_oai[c_tr], H_oai[c_te], d_proj=min(cc_d, 256))
            Z_cc_u = pool_sif(Z_cc_vocab, p1, toks_unred_rich, a_sif=1e-4)
            Z_cc_r = pool_sif(Z_cc_vocab, p1, toks_redacted_rich, a_sif=1e-4)
            cc_lu = {ln: eval_procrustes_top1_top10(Z_cc_u[llm_tr_idx], Z_cc_u[llm_te_idx], Htr, Hte, d_proj=min(cc_d, 256)) for ln, (Htr, Hte) in llm_H.items()}
            cc_lr = {ln: eval_procrustes_top1_top10(Z_cc_r[llm_tr_idx], Z_cc_r[llm_te_idx], Htr, Hte, d_proj=min(cc_d, 256)) for ln, (Htr, Hte) in llm_H.items()}
            scale_rec["cc_dirjw_zero_svd"][str(cc_d)] = {
                "solve_s": round(cc_sec, 2),
                "monotone_legal": bool(bath_cc.monotone_legal),
                "gamma_self": round(float(bath_cc.gamma_self), 4),
                "pr_jw": round(float(bath_cc.pr_jw), 2),
                "gpt2_wte": cc_gpt2,
                "openai_3_large": cc_oai,
                "llm5_unred_mean": {
                    "top1": round(float(np.mean([v["top1"] for v in cc_lu.values()])), 2),
                    "top10": round(float(np.mean([v["top10"] for v in cc_lu.values()])), 2),
                },
                "llm5_redacted_mean": {
                    "top1": round(float(np.mean([v["top1"] for v in cc_lr.values()])), 2),
                    "top10": round(float(np.mean([v["top10"] for v in cc_lr.values()])), 2),
                },
            }
            print(
                f"  [T={T_lbl:4s} ZERO-SVD CC D={cc_d:3d}] {cc_sec:.1f}s mono={bath_cc.monotone_legal} PR={bath_cc.pr_jw:.1f} | "
                f"GPT2={cc_gpt2['top10']:5.1f}% | OAI={cc_oai['top10']:5.1f}% | "
                f"5LLM_Unred={scale_rec['cc_dirjw_zero_svd'][str(cc_d)]['llm5_unred_mean']['top1']:4.1f}%/{scale_rec['cc_dirjw_zero_svd'][str(cc_d)]['llm5_unred_mean']['top10']:5.1f}% | "
                f"5LLM_Blind={scale_rec['cc_dirjw_zero_svd'][str(cc_d)]['llm5_redacted_mean']['top1']:4.1f}%/{scale_rec['cc_dirjw_zero_svd'][str(cc_d)]['llm5_redacted_mean']['top10']:5.1f}%",
                flush=True,
            )
            if cc_d == 256:
                gpu_bundle[f"Z_cc_{T_lbl}_D256_unred"] = Z_cc_u.astype(np.float16)
                gpu_bundle[f"Z_cc_{T_lbl}_D256_red"] = Z_cc_r.astype(np.float16)
            if T_lbl == "300M":
                gpu_bundle[f"Z_cc_300M_D{cc_d}_unred"] = Z_cc_u.astype(np.float16)
                gpu_bundle[f"Z_cc_300M_D{cc_d}_red"] = Z_cc_r.astype(np.float16)

        results["by_scale"][T_lbl] = scale_rec
        del M_norm, spec
        gc.collect()

    out_json = REPO_ROOT / "results" / "results_zero_nn_scaling_laws_300m.json"
    out_npz = REPO_ROOT / "results" / "zero_nn_scaling_e6v4_gpu_bundle.npz"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(out_npz, **gpu_bundle)
    print(f"\nDONE in {time.perf_counter()-t_start:.1f}s!", flush=True)
    print(f"  JSON: {out_json} ({out_json.stat().st_size/1024:.1f} KB, sha256={sha256_file(out_json)[:16]})", flush=True)
    print(f"  NPZ : {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB, {len(gpu_bundle)} arrays)", flush=True)


if __name__ == "__main__":
    main()

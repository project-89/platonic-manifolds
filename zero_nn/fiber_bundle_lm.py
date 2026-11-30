"""
Analytical Fiber-Bundle Pure-Physics Language Model Primitives (`zero_nn/fiber_bundle_lm.py`).

Pure NumPy/SciPy implementation (zero neural networks, zero backpropagation, zero SGD) combining:
  1. Contractive Long-Range Semantic Base (`build_centered_semantic_atlas`,
     `rollout_causal_semantic_base`):
     Strictly causal article-level exponential moving average on the train-mean-centered
     Coherence Capital unit sphere S^{d-1}, weighted by unsupervised train unigram SIF
     weights. Resets cleanly at article boundaries (zero cross-article leakage, exact
     0.0e+00 future leakage, zero discrete token-ID cache).
  2. Exact Chen & Goodman (1999) Modified Kneser-Ney Count Models (`fit_mkn3_from_train`,
     `fit_mkn4_backoff_from_train`, `mkn_discounts_from_counts`):
     Closed-form three-discount (D1, D2, D3+) modified Kneser-Ney trigram (with true
     trigram-continuation lower-order bigrams) and 4-gram (backing off to exact MKN-3),
     exposed as exact sparse CSR rows enabling exact full-vocabulary Boltzmann-Gibbs
     partition normalization with machine-precision unit probability sum.
  3. Exact Full-Vocabulary Canonical Boltzmann-Gibbs Fiber-Bundle Scoring
     (`score_gibbs_fiber_bundle_cpu64`):
     Computes exact log-linear Gibbs probabilities
       log p~(v | h_t) = tau * log p_base(v | h_t) + beta_base <b_t, W_in[v]>
                         + gate_t * beta_fib <f_t, W_in[v]>
     normalized over the entire vocabulary V (exact logsumexp, zero truncation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def mkn_discounts_from_counts(counts: np.ndarray) -> Tuple[float, float, float]:
    """
    Exact Chen & Goodman (1999) Modified Kneser-Ney discounts (D1, D2, D3+) strictly from
    training n-gram count-of-counts (n1, n2, n3, n4). Falls back gracefully to D = 0.75
    only if a tiny synthetic corpus has zero n1/n2/n3 counts.
    """
    c = np.asarray(counts, dtype=np.int64)
    n1 = float(np.sum(c == 1))
    n2 = float(np.sum(c == 2))
    n3 = float(np.sum(c == 3))
    n4 = float(np.sum(c == 4))
    if n1 <= 0.0 or n2 <= 0.0:
        return (0.75, 0.75, 0.75)
    y = n1 / (n1 + 2.0 * n2)
    d1 = max(0.0, min(1.0 - 1e-6, 1.0 - 2.0 * y * (n2 / n1)))
    d2 = max(0.0, min(2.0 - 1e-6, 2.0 - 3.0 * y * (n3 / n2))) if n3 > 0.0 else d1
    d3p = max(0.0, min(3.0 - 1e-6, 3.0 - 4.0 * y * (n4 / n3))) if (n3 > 0.0 and n4 > 0.0) else d2
    return (float(d1), float(d2), float(d3p))


def build_centered_semantic_atlas(
    U_out: np.ndarray,
    train_unigram_counts: np.ndarray,
    *,
    eos_id: Optional[int] = None,
    sif_a: float = 1e-3,
    center: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct train-unigram-centered unit embeddings U_sem on S^{d-1} and unsupervised
    SIF token weights strictly from train-only unigram counts.

    Returns:
      U_sem   : (V, d) float32 unit vectors (mean-centered if center=True)
      sif_w   : (V,) float32 weights a / (a + p_uni(v)) (or ones if sif_a <= 0 or inf)
      u_bar   : (d,) float64 train unigram mean vector subtracted when center=True
    """
    U = np.asarray(U_out, dtype=np.float64)
    V, d = U.shape
    c = np.asarray(train_unigram_counts, dtype=np.float64).copy()
    _require(c.shape == (V,), f"Expected counts shape ({V},), got {c.shape}.")
    if eos_id is not None and 0 <= int(eos_id) < V:
        c[int(eos_id)] = 0.0
    total = float(np.sum(c))
    _require(total > 0.0, "train_unigram_counts must have positive total mass.")
    p_uni = c / total

    active_mask = np.linalg.norm(U, axis=1, keepdims=True) > 1e-12
    u_bar = np.sum(p_uni[:, None] * U, axis=0)
    if center:
        U_work = U - u_bar[None, :]
    else:
        U_work = U.copy()
    norms = np.linalg.norm(U_work, axis=1, keepdims=True)
    # Inactive (originally zero) rows stay exact zero — never get spurious -u_bar direction!
    U_sem = np.where(active_mask & (norms > 1e-12), U_work / np.maximum(norms, 1e-12), 0.0)

    if math.isinf(sif_a) or sif_a <= 0.0:
        sif_w = np.ones(V, dtype=np.float32)
    else:
        sif_w = (float(sif_a) / (float(sif_a) + p_uni)).astype(np.float32)
    return U_sem.astype(np.float32), sif_w, u_bar


def rollout_causal_semantic_base(
    articles_blocks: Sequence[Sequence[np.ndarray]],
    U_sem: np.ndarray,
    sif_w: np.ndarray,
    *,
    decay_lambda: float = 0.98,
    min_block_len: int = 4,
    reset_per_block: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal contractive semantic base rollout across articles.

    Each article is a sequence of 1D integer token blocks (e.g., paragraphs between
    `<|endoftext|>` markers). The exponential moving average
      m_t = decay_lambda * m_{t-1} + sif_w[w_t] * U_sem[w_t]
      b_t = m_t / ||m_t||_2
    integrates ONLY tokens <= t strictly within the current article (resets to 0 at every
    article boundary, or every block if reset_per_block=True).

    For every block with length >= min_block_len and each step t in 1..L-2 (predicting
    target token blk[t+1] from history <= t), emits:
      p2_ids : (N,) int32 token at t-2 (or -1 when t == 1)
      p1_ids : (N,) int32 token at t-1
      cur_ids: (N,) int32 token at t
      tgt_ids: (N,) int32 token at t+1
      B_sem  : (N, d) float32 unit semantic base vector strictly causal up to t.
    """
    _require(0.0 <= float(decay_lambda) < 1.0, "decay_lambda must lie in [0, 1).")
    U = np.asarray(U_sem, dtype=np.float32)
    w_arr = np.asarray(sif_w, dtype=np.float32)
    d = U.shape[1]
    lam = np.float32(decay_lambda)

    total_n = 0
    for art in articles_blocks:
        for blk in art:
            L = len(blk)
            if L >= min_block_len:
                total_n += L - 2

    p2_out = np.empty(total_n, dtype=np.int32)
    p1_out = np.empty(total_n, dtype=np.int32)
    cur_out = np.empty(total_n, dtype=np.int32)
    tgt_out = np.empty(total_n, dtype=np.int32)
    B_out = np.empty((total_n, d), dtype=np.float32)

    pos = 0
    for art in articles_blocks:
        m = np.zeros(d, dtype=np.float32)
        for blk in art:
            if reset_per_block:
                m = np.zeros(d, dtype=np.float32)
            L = len(blk)
            if L == 0:
                continue
            if L < min_block_len:
                for tok in blk.tolist():
                    ti = int(tok)
                    m = lam * m + w_arr[ti] * U[ti]
                continue

            # Feed index 0 strictly before predicting index 2 from (0, 1)
            t0 = int(blk[0])
            m = lam * m + w_arr[t0] * U[t0]
            for idx in range(1, L - 1):
                wt = int(blk[idx])
                m = lam * m + w_arr[wt] * U[wt]
                nm = float(np.linalg.norm(m))
                B_out[pos] = (m / nm) if nm > 1e-12 else U[wt]
                p2_out[pos] = int(blk[idx - 2]) if idx >= 2 else -1
                p1_out[pos] = int(blk[idx - 1])
                cur_out[pos] = wt
                tgt_out[pos] = int(blk[idx + 1])
                pos += 1
            # Feed final token of block into article memory for subsequent blocks
            tl = int(blk[L - 1])
            m = lam * m + w_arr[tl] * U[tl]

    return p2_out, p1_out, cur_out, tgt_out, B_out


@dataclass
class ExactMKN3EvalTables:
    """Exact Chen & Goodman (1999) Modified Kneser-Ney 3-gram tables scoped to evaluation contexts."""

    vocab_size: int
    discounts_3: Tuple[float, float, float]
    discounts_2: Tuple[float, float, float]
    p_uni_cont: np.ndarray        # (V,) float64 exact unigram continuation distribution (sum = 1)
    gamma2: np.ndarray            # (V,) float64 per-w1 bigram backoff mass
    A2_csr: sp.csr_matrix         # (V, V) float32 sparse discounted lower-order bigram probabilities
    u_ctx2: np.ndarray            # (M,) uint64 sorted unique (w0 << 16 | w1) eval contexts
    gamma3: np.ndarray            # (M,) float64 per-context trigram backoff mass
    A3_csr: sp.csr_matrix         # (M, V) float32 sparse discounted trigram probabilities
    ctx2_idx: np.ndarray          # (N,) int32 mapping each eval transition to row in A3_csr / gamma3
    n_unique_train_trigrams: int
    n_unique_lower_bigrams: int


@dataclass
class ExactMKN4EvalTables:
    """Exact 4-gram discounted interpolation backing off cleanly to ExactMKN3EvalTables."""

    discounts_4: Tuple[float, float, float]
    u_ctx3: np.ndarray            # (M4,) uint64 sorted unique (w_{-2}<<32 | w_{-1}<<16 | w_0) contexts
    gamma4: np.ndarray            # (M4,) float64 per-3gram-context backoff mass
    A4_csr: sp.csr_matrix         # (M4, V) float32 sparse discounted 4-gram probabilities
    ctx3_idx: np.ndarray          # (N,) int32 row index in A4_csr, or -1 if t < 2 (pure MKN-3 backoff)
    n_matching_unique_4grams: int


def fit_mkn3_eval_tables(
    train_tokens: np.ndarray,
    eval_prev: np.ndarray,
    eval_cur: np.ndarray,
    *,
    vocab_size: int,
    eos_id: int = 50256,
    uni_eps: float = 1e-3,
) -> ExactMKN3EvalTables:
    """
    Build exact Chen & Goodman (1999) Modified Kneser-Ney 3-gram probability tables strictly
    from `train_tokens` (skipping `eos_id`), restricted to the unique bigram contexts appearing
    in `(eval_prev, eval_cur)` for memory efficiency without any approximation.

    For every transition i with context (p_i, c_i) and row q_i = ctx2_idx[i], the exact
    full-vocabulary probability row over v in 0..V-1 is:
      p_MKN3(v | p_i, c_i) = A3_csr[q_i, v] + gamma3[q_i] * A2_csr[c_i, v]
                             + gamma3[q_i] * gamma2[c_i] * p_uni_cont[v]
    and sums identically to 1.0 over all v in 0..V-1.
    """
    V = int(vocab_size)
    _require(V <= 65536, "16-bit packed n-gram keys require vocab_size <= 65536.")
    tr = np.asarray(train_tokens, dtype=np.int64)
    p = tr[:-2].astype(np.uint64)
    m = tr[1:-1].astype(np.uint64)
    n = tr[2:].astype(np.uint64)
    ok = (p != eos_id) & (m != eos_id) & (n != eos_id)
    tri_keys = (p[ok] << np.uint64(32)) | (m[ok] << np.uint64(16)) | n[ok]
    del p, m, n, ok
    tri_keys.sort()

    chg = np.empty(len(tri_keys) + 1, dtype=np.bool_)
    chg[0] = True
    chg[-1] = True
    chg[1:-1] = tri_keys[1:] != tri_keys[:-1]
    idx = np.flatnonzero(chg)
    del chg
    u_tri = tri_keys[idx[:-1]]
    c_tri = np.diff(idx).astype(np.int32)
    del tri_keys, idx
    n_uniq_tri = int(len(u_tri))
    D3 = mkn_discounts_from_counts(c_tri)

    # Lower-order bigram true continuation counts: N1+(*, w1, w2)
    bi_from_tri = u_tri & np.uint64(0xFFFFFFFF)
    bi_from_tri.sort()
    chg2 = np.empty(len(bi_from_tri) + 1, dtype=np.bool_)
    chg2[0] = True
    chg2[-1] = True
    chg2[1:-1] = bi_from_tri[1:] != bi_from_tri[:-1]
    idx2 = np.flatnonzero(chg2)
    del chg2
    u_bi = bi_from_tri[idx2[:-1]]
    c_bi = np.diff(idx2).astype(np.int32)
    del bi_from_tri, idx2
    n_uniq_bi = int(len(u_bi))
    D2 = mkn_discounts_from_counts(c_bi)

    w1_b = (u_bi >> np.uint64(16)).astype(np.int32)
    w2_b = (u_bi & np.uint64(0xFFFF)).astype(np.int32)
    uni_cont = np.bincount(w2_b, minlength=V).astype(np.float64)
    p_uni_cont = (uni_cont + float(uni_eps)) / float(np.sum(uni_cont + float(uni_eps)))

    b_tot = np.bincount(w1_b, weights=c_bi.astype(np.float64), minlength=V)
    b_n1 = np.bincount(w1_b[c_bi == 1], minlength=V).astype(np.float64)
    b_n2 = np.bincount(w1_b[c_bi == 2], minlength=V).astype(np.float64)
    b_n3p = np.bincount(w1_b[c_bi >= 3], minlength=V).astype(np.float64)
    gamma2 = np.where(
        b_tot > 0.0,
        (D2[0] * b_n1 + D2[1] * b_n2 + D2[2] * b_n3p) / np.maximum(b_tot, 1.0),
        1.0,
    )
    d2_val = np.where(c_bi == 1, D2[0], np.where(c_bi == 2, D2[1], D2[2]))
    a2_val = np.maximum(c_bi.astype(np.float64) - d2_val, 0.0) / np.maximum(b_tot[w1_b], 1.0)
    A2_csr = sp.csr_matrix((a2_val, (w1_b, w2_b)), shape=(V, V), dtype=np.float64)
    del w1_b, w2_b, a2_val, d2_val, u_bi, c_bi

    # Filter exact train trigrams to unique evaluation bigram contexts
    q_ctx2 = (np.asarray(eval_prev, dtype=np.uint64) << np.uint64(16)) | np.asarray(eval_cur, dtype=np.uint64)
    u_ctx2 = np.unique(q_ctx2)
    tri_ctx = u_tri >> np.uint64(16)
    pos = np.searchsorted(u_ctx2, tri_ctx)
    pos_c = np.minimum(pos, len(u_ctx2) - 1)
    hit = u_ctx2[pos_c] == tri_ctx
    ut_v = u_tri[hit]
    ct_v = c_tri[hit]
    ctx_i = pos_c[hit].astype(np.int32)
    w2_t = (ut_v & np.uint64(0xFFFF)).astype(np.int32)
    del u_tri, c_tri, tri_ctx, pos, pos_c, hit, ut_v

    M = len(u_ctx2)
    t_tot = np.bincount(ctx_i, weights=ct_v.astype(np.float64), minlength=M)
    t_n1 = np.bincount(ctx_i[ct_v == 1], minlength=M).astype(np.float64)
    t_n2 = np.bincount(ctx_i[ct_v == 2], minlength=M).astype(np.float64)
    t_n3p = np.bincount(ctx_i[ct_v >= 3], minlength=M).astype(np.float64)
    gamma3 = np.where(
        t_tot > 0.0,
        (D3[0] * t_n1 + D3[1] * t_n2 + D3[2] * t_n3p) / np.maximum(t_tot, 1.0),
        1.0,
    )
    d3_val = np.where(ct_v == 1, D3[0], np.where(ct_v == 2, D3[1], D3[2]))
    a3_val = np.maximum(ct_v.astype(np.float64) - d3_val, 0.0) / np.maximum(t_tot[ctx_i], 1.0)
    A3_csr = sp.csr_matrix((a3_val, (ctx_i, w2_t)), shape=(M, V), dtype=np.float64)
    ctx2_idx = np.searchsorted(u_ctx2, q_ctx2).astype(np.int32)

    return ExactMKN3EvalTables(
        vocab_size=V,
        discounts_3=D3,
        discounts_2=D2,
        p_uni_cont=p_uni_cont,
        gamma2=gamma2,
        A2_csr=A2_csr,
        u_ctx2=u_ctx2,
        gamma3=gamma3,
        A3_csr=A3_csr,
        ctx2_idx=ctx2_idx,
        n_unique_train_trigrams=n_uniq_tri,
        n_unique_lower_bigrams=n_uniq_bi,
    )


def compute_exact_train_4gram_discounts(
    train_tokens: np.ndarray,
    *,
    eos_id: int = 50256,
) -> Tuple[Tuple[float, float, float], int]:
    """
    Compute exact full-corpus Chen & Goodman (1999) 4-gram discounts (D4_1, D4_2, D4_3+)
    strictly from ALL valid 4-grams in `train_tokens` (exact 64-bit packed keys, zero
    evaluation-context dependence!).
    """
    tr = np.asarray(train_tokens, dtype=np.int64)
    a = tr[:-3].astype(np.uint64)
    b = tr[1:-2].astype(np.uint64)
    c = tr[2:-1].astype(np.uint64)
    d_tok = tr[3:].astype(np.uint64)
    ok = (a != eos_id) & (b != eos_id) & (c != eos_id) & (d_tok != eos_id)
    k4_all = (a[ok] << np.uint64(48)) | (b[ok] << np.uint64(32)) | (c[ok] << np.uint64(16)) | d_tok[ok]
    del a, b, c, d_tok, ok
    k4_all.sort()
    chg = np.empty(len(k4_all) + 1, dtype=np.bool_)
    chg[0] = True
    chg[-1] = True
    chg[1:-1] = k4_all[1:] != k4_all[:-1]
    idx = np.flatnonzero(chg)
    del chg, k4_all
    counts_4 = np.diff(idx).astype(np.int32)
    del idx
    return mkn_discounts_from_counts(counts_4), int(len(counts_4))


def fit_mkn4_eval_tables(
    train_tokens: np.ndarray,
    eval_p2: np.ndarray,
    eval_p1: np.ndarray,
    eval_cur: np.ndarray,
    *,
    vocab_size: int,
    eos_id: int = 50256,
    discounts_4: Optional[Tuple[float, float, float]] = None,
    chunk_size: int = 10_000_000,
) -> ExactMKN4EvalTables:
    """
    Build exact discounted 4-gram interpolation tables backing off cleanly to MKN-3, strictly
    from `train_tokens` (skipping `eos_id`). Discounts `discounts_4` are computed strictly from
    ALL train 4-grams (never from eval-filtered 4-grams!) unless explicitly provided.
    """
    V = int(vocab_size)
    _require(V <= 65536, "16-bit packed 4-gram keys require vocab_size <= 65536.")
    tr = np.asarray(train_tokens, dtype=np.int64)
    D4 = compute_exact_train_4gram_discounts(tr, eos_id=eos_id)[0] if discounts_4 is None else tuple(float(x) for x in discounts_4)
    p2 = np.asarray(eval_p2, dtype=np.int64)
    p1 = np.asarray(eval_p1, dtype=np.int64)
    cur = np.asarray(eval_cur, dtype=np.int64)

    valid_eval = (p2 >= 0) & (p2 != eos_id)
    q_ctx3_valid = (
        (p2[valid_eval].astype(np.uint64) << np.uint64(32))
        | (p1[valid_eval].astype(np.uint64) << np.uint64(16))
        | cur[valid_eval].astype(np.uint64)
    )
    u_ctx3 = np.unique(q_ctx3_valid)
    M4 = len(u_ctx3)

    if M4 == 0:
        return ExactMKN4EvalTables(
            discounts_4=D4,
            u_ctx3=u_ctx3,
            gamma4=np.empty(0, dtype=np.float64),
            A4_csr=sp.csr_matrix((0, V), dtype=np.float64),
            ctx3_idx=np.full(len(cur), -1, dtype=np.int32),
            n_matching_unique_4grams=0,
        )

    kept_ctx: List[np.ndarray] = []
    kept_tgt: List[np.ndarray] = []
    n_tr = len(tr)
    for s0 in range(0, max(0, n_tr - 3), int(chunk_size)):
        s1 = min(n_tr - 3, s0 + int(chunk_size))
        a = tr[s0:s1].astype(np.uint64)
        b = tr[s0 + 1 : s1 + 1].astype(np.uint64)
        c = tr[s0 + 2 : s1 + 2].astype(np.uint64)
        d_tok = tr[s0 + 3 : s1 + 3].astype(np.uint64)
        ok = (a != eos_id) & (b != eos_id) & (c != eos_id) & (d_tok != eos_id)
        if not np.any(ok):
            continue
        ctx3 = (a[ok] << np.uint64(32)) | (b[ok] << np.uint64(16)) | c[ok]
        pos = np.searchsorted(u_ctx3, ctx3)
        pos_c = np.minimum(pos, M4 - 1)
        hit = u_ctx3[pos_c] == ctx3
        if np.any(hit):
            kept_ctx.append(pos_c[hit].astype(np.uint64))
            kept_tgt.append(d_tok[ok][hit].astype(np.uint64))

    if not kept_ctx:
        ctx3_idx = np.full(len(cur), -1, dtype=np.int32)
        ctx3_idx[valid_eval] = np.searchsorted(u_ctx3, q_ctx3_valid).astype(np.int32)
        return ExactMKN4EvalTables(
            discounts_4=D4,
            u_ctx3=u_ctx3,
            gamma4=np.ones(M4, dtype=np.float64),
            A4_csr=sp.csr_matrix((M4, V), dtype=np.float64),
            ctx3_idx=ctx3_idx,
            n_matching_unique_4grams=0,
        )

    k4 = (np.concatenate(kept_ctx) << np.uint64(16)) | np.concatenate(kept_tgt)
    del kept_ctx, kept_tgt
    k4.sort()
    chg4 = np.empty(len(k4) + 1, dtype=np.bool_)
    chg4[0] = True
    chg4[-1] = True
    chg4[1:-1] = k4[1:] != k4[:-1]
    idx4 = np.flatnonzero(chg4)
    del chg4
    u4 = k4[idx4[:-1]]
    c4 = np.diff(idx4).astype(np.int32)
    del k4, idx4

    c4_i = (u4 >> np.uint64(16)).astype(np.int32)
    w4_t = (u4 & np.uint64(0xFFFF)).astype(np.int32)

    q4_tot = np.bincount(c4_i, weights=c4.astype(np.float64), minlength=M4)
    q4_n1 = np.bincount(c4_i[c4 == 1], minlength=M4).astype(np.float64)
    q4_n2 = np.bincount(c4_i[c4 == 2], minlength=M4).astype(np.float64)
    q4_n3p = np.bincount(c4_i[c4 >= 3], minlength=M4).astype(np.float64)
    gamma4 = np.where(
        q4_tot > 0.0,
        (D4[0] * q4_n1 + D4[1] * q4_n2 + D4[2] * q4_n3p) / np.maximum(q4_tot, 1.0),
        1.0,
    )
    d4_val = np.where(c4 == 1, D4[0], np.where(c4 == 2, D4[1], D4[2]))
    a4_val = np.maximum(c4.astype(np.float64) - d4_val, 0.0) / np.maximum(q4_tot[c4_i], 1.0)
    A4_csr = sp.csr_matrix((a4_val, (c4_i, w4_t)), shape=(M4, V), dtype=np.float64)

    ctx3_idx = np.full(len(cur), -1, dtype=np.int32)
    ctx3_idx[valid_eval] = np.searchsorted(u_ctx3, q_ctx3_valid).astype(np.int32)

    return ExactMKN4EvalTables(
        discounts_4=D4,
        u_ctx3=u_ctx3,
        gamma4=gamma4,
        A4_csr=A4_csr,
        ctx3_idx=ctx3_idx,
        n_matching_unique_4grams=int(len(u4)),
    )


def build_exact_mkn_prob_batch(
    mkn3: ExactMKN3EvalTables,
    cur_batch: np.ndarray,
    ctx2_batch: np.ndarray,
    *,
    mkn4: Optional[ExactMKN4EvalTables] = None,
    ctx3_batch: Optional[np.ndarray] = None,
    dtype: Any = np.float64,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct the exact full-vocabulary probability matrix P (B, V) and exact backoff
    gate vector gamma_bo (B,) for a batch of evaluation transitions.
    """
    cur_b = np.asarray(cur_batch, dtype=np.int32)
    c2_b = np.asarray(ctx2_batch, dtype=np.int32)
    g3_b = mkn3.gamma3[c2_b].astype(dtype, copy=False)
    g2_b = mkn3.gamma2[cur_b].astype(dtype, copy=False)
    p_u = mkn3.p_uni_cont.astype(dtype, copy=False)

    P = mkn3.A3_csr[c2_b].toarray().astype(dtype, copy=False)
    P += g3_b[:, None] * mkn3.A2_csr[cur_b].toarray().astype(dtype, copy=False)
    P += (g3_b * g2_b)[:, None] * p_u[None, :]
    gate = g3_b

    if mkn4 is not None and ctx3_batch is not None:
        c3_b = np.asarray(ctx3_batch, dtype=np.int32)
        has4 = c3_b >= 0
        if np.any(has4):
            idx4 = c3_b[has4]
            g4_sub = mkn4.gamma4[idx4].astype(dtype, copy=False)
            P[has4] = mkn4.A4_csr[idx4].toarray().astype(dtype, copy=False) + g4_sub[:, None] * P[has4]
            gate = np.ones(len(cur_b), dtype=dtype)
            gate[~has4] = g3_b[~has4]
            gate[has4] = g4_sub
    return P, gate


def score_gibbs_fiber_bundle_cpu64(
    P_base: np.ndarray,
    targets: np.ndarray,
    W_in: np.ndarray,
    *,
    B_sem: Optional[np.ndarray] = None,
    F_fib: Optional[np.ndarray] = None,
    gate_fib: Optional[np.ndarray] = None,
    tau_base: float = 1.0,
    beta_base: float = 0.0,
    beta_fib: float = 0.0,
) -> Dict[str, Any]:
    """
    Exact float64 CPU reference scorer for canonical Boltzmann-Gibbs Fiber-Bundle coupling.
    Returns per-token NLL vector and exact probability-sum audit error.
    """
    P64 = np.asarray(P_base, dtype=np.float64)
    tgt = np.asarray(targets, dtype=np.int64)
    W64 = np.asarray(W_in, dtype=np.float64)
    B_sz = P64.shape[0]

    max_base_norm_err = float(np.max(np.abs(np.sum(P64, axis=1) - 1.0)))
    logits = float(tau_base) * np.log(np.maximum(P64, 1e-300))
    if B_sem is not None and float(beta_base) != 0.0:
        logits = logits + float(beta_base) * (np.asarray(B_sem, dtype=np.float64) @ W64.T)
    if F_fib is not None and float(beta_fib) != 0.0:
        dot_f = np.asarray(F_fib, dtype=np.float64) @ W64.T
        if gate_fib is not None:
            logits = logits + (float(beta_fib) * np.asarray(gate_fib, dtype=np.float64))[:, None] * dot_f
        else:
            logits = logits + float(beta_fib) * dot_f

    rm = np.max(logits, axis=1, keepdims=True)
    exp_s = np.exp(logits - rm)
    z_sum = np.sum(exp_s, axis=1)
    lse = rm[:, 0] + np.log(z_sum)
    probs_norm = exp_s / z_sum[:, None]
    max_gibbs_norm_err = float(np.max(np.abs(np.sum(probs_norm, axis=1) - 1.0)))
    nll = lse - logits[np.arange(B_sz), tgt]
    return {
        "nll": nll,
        "max_base_norm_err": max_base_norm_err,
        "max_gibbs_norm_err": max_gibbs_norm_err,
    }

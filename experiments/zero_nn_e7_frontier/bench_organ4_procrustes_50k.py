#!/usr/bin/env python3
"""
Unified 50K Coherence Capital Atlas x Organ 4 Analytical Procrustes Gauge Transport Benchmark (v2.1.0).

Remediated against Claude Fable 5.2 Round-1 & Round-2 findings (closing R2-P1-1 and R2-P2-1..12):
  - Pillar 1: Fair non-by-construction contrasts (`npd_span_deletion_with_z_super`, single-vector
              `outer_joint` for `flat_unfolded_gauge`, signed commuting Abelian control
              `SO(2)^20 x O(1)^8` allowing det=-1 reflections in a fixed Schur/eigenvector
              heuristic basis Q — NOT jointly optimized) on genuinely fresh unseen seeds
              `42711..42730`.
  - Pillar 2: Exact 60 real Wikipedia articles (zero split articles across 20 disjoint chunks),
              all hyperparameters/per-arm alphas/per-arm betas/count-scaled & zero-prior Ridge
              configs read strictly from `val_calibration_organ4_procrustes_50k.json`, full
              relaxation optimization telemetry, 20-context count-model normalization checks,
              and 3-arm MPS-vs-CPU64 parity (both mean and max per-token NLL diff).
  - Pillar 3: Exact 33 post-1202 Wikipedia articles (min_block >= 1389, zero overlap with
              val/v1.0/v1.1/v1.2.0; re-evaluated after Round-1 audit fixes), 10,000-draw
              article-clustered bootstrap contrasts on Top-1, Top-10, MRR, AND forward-vs-reversed
              order, plus leave-one-out mean-shift-removed 2x2 order score.
  - Pillar 4: 100 role-swaps (4 x 25 strata) + 30 direct negations + 30 polarity-inversion triplets,
              evaluated with both val-centered 2x2 and orientation-correct per-stratum canonical LOO
              mean-shift-removed 2x2 scores, plus punctuation-normalized 0-overlap verification
              against WikiText-103 val & test.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

_orig_find_spec = importlib.util.find_spec


def _text_only_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
    if name == "torchvision" or name.startswith("torchvision."):
        return None
    return _orig_find_spec(name, *args, **kwargs)


importlib.util.find_spec = _text_only_find_spec
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
_PLATONIC_CANDIDATES = [
    ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds",
    ROOT.parents[3] / "coherence-lattice" / "platonic-manifolds",
]
PLATONIC_ROOT = next(p for p in _PLATONIC_CANDIDATES if (p / "zero_nn").exists())
TOK_PATH = ROOT.parent.parent / "coherence-lattice-compression" / "results" / "gate20a_v2_dryrun_svd" / "wikitext103_gpt2_tokens.pt"
CACHE_DIR = ROOT / "cache"
CAL_JSON = ROOT / "val_calibration_organ4_procrustes_50k.json"
OUT_JSON = ROOT / "results_organ4_procrustes_50k.json"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
GPT2_SNAP = HF_HUB / "models--gpt2" / "snapshots" / "607a30d783dfa663caf39e06633721c8d4cfcd7e"
QWEN_SNAP = HF_HUB / "models--Qwen--Qwen2.5-1.5B" / "snapshots" / "8faed761d45a263340a0528343f099c05c9a4323"

if str(PLATONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATONIC_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zero_nn import (
    embed_sentence_coherence_capital,
    fit_abelian_torus_u1,
    fit_procrustes_orthogonal,
    fit_ridge_linear_operator,
    fit_rigid_procrustes,
    holm_adjust,
    max_orthogonality_error,
    max_pairwise_commutator,
    real_schur_torus_basis,
    relax_spherical_nematic_batch_diagnostics,
    row_l2_normalize,
    transport_sentence_bidirectional_gauge,
)
from organ4_compositional_probes import (
    build_direct_negation_pairs,
    build_polarity_inversion_triplets,
    build_role_swap_pairs,
)
from organ4_pillar1_r_super_npd import (
    FRESH_SEEDS_P1,
    exact_wilcoxon_signed_rank_two_sided,
    run_pillar1_20_seeds,
)

EOS_ID = 50256


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n))
    perm = np.abs(np.mean(diff[None, :] * signs, axis=1))
    p_2s = float((1 + np.sum(perm >= abs(obs) - 1e-12)) / (n_boot + 1))
    return {
        "delta": round(obs, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "p_2s": round(p_2s, 6),
    }


def cluster_paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, cluster_ids: List[str], n_boot: int = 2000, seed: int = 42
) -> Dict[str, float]:
    """Article-clustered paired bootstrap 95% CI and cluster sign-flip p-value."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    clusters: Dict[str, List[int]] = {}
    for i, cid in enumerate(cluster_ids):
        clusters.setdefault(cid, []).append(i)
    c_keys = sorted(clusters.keys())
    c_sums = np.array([float(np.sum(diff[clusters[k]])) for k in c_keys], dtype=np.float64)
    c_lens = np.array([float(len(clusters[k])) for k in c_keys], dtype=np.float64)
    C = len(c_keys)
    obs = float(np.sum(c_sums) / np.sum(c_lens))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, C, size=(n_boot, C))
    boots = np.sum(c_sums[idx], axis=1) / np.sum(c_lens[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, C))
    perm = np.abs(np.sum(c_sums[None, :] * signs, axis=1) / float(np.sum(c_lens)))
    p_2s = float((1 + np.sum(perm >= abs(obs) - 1e-12)) / (n_boot + 1))
    return {
        "delta": round(obs, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "p_2s": round(p_2s, 6),
        "n_clusters": C,
    }


def solve_full_bank_from_cached_stats(
    npz_path: Path,
    reg_lam_proc: float,
    reg_lam_ridge_fixed: float,
    cs_cfg: Dict[str, Any],
    zp_cfg: Dict[str, Any],
    min_count: int = 50,
) -> Dict[str, Any]:
    """Build exact matched Procrustes O(d), Abelian SO(2)^{d/2}, fixed/count-scaled/zero-prior Ridge, and Permuted banks."""
    dat = np.load(npz_path)
    tok_to_slot = dat["tok_to_slot"]
    counts = dat["counts"]
    M_glob, G_glob = dat["M_glob"], dat["G_glob"]
    M_slots, G_slots = dat["M_slots"], dat["G_slots"]
    K, d, _ = M_slots.shape
    eye_p = float(reg_lam_proc) * np.eye(d, dtype=np.float64)

    R_proc = np.empty((K + 1, d, d), dtype=np.float64)
    R_ab = np.empty((K + 1, d, d), dtype=np.float64)
    R_ridge = np.empty((K + 1, d, d), dtype=np.float64)
    R_ridge_cs = np.empty((K + 1, d, d), dtype=np.float64)
    R_ridge_zp = np.empty((K + 1, d, d), dtype=np.float64)

    R_fb_p = fit_procrustes_orthogonal(M_glob + eye_p)
    Q_ab = real_schur_torus_basis(R_fb_p)
    R_proc[:] = R_fb_p
    R_ab[:] = fit_abelian_torus_u1(M_glob + eye_p, Q_basis=Q_ab)
    R_ridge[:] = fit_ridge_linear_operator(G_glob, M_glob, reg_lam=reg_lam_ridge_fixed, shrink_to_identity=True)
    R_ridge_cs[:] = fit_ridge_linear_operator(
        G_glob, M_glob, reg_lam=float(cs_cfg["lam_rel"]) * (float(counts[K]) / float(d)),
        shrink_to_identity=bool(cs_cfg["shrink_to_identity"]),
    )
    R_ridge_zp[:] = fit_ridge_linear_operator(
        G_glob, M_glob, reg_lam=float(zp_cfg["lam_rel"]) * (float(counts[K]) / float(d)),
        shrink_to_identity=bool(zp_cfg["shrink_to_identity"]),
    )

    fitted: List[int] = []
    for s in range(K):
        if int(counts[s]) < int(min_count):
            continue
        R_proc[s] = fit_procrustes_orthogonal(M_slots[s] + eye_p)
        R_ab[s] = fit_abelian_torus_u1(M_slots[s] + eye_p, Q_basis=Q_ab)
        R_ridge[s] = fit_ridge_linear_operator(G_slots[s], M_slots[s], reg_lam=reg_lam_ridge_fixed, shrink_to_identity=True)
        R_ridge_cs[s] = fit_ridge_linear_operator(
            G_slots[s], M_slots[s], reg_lam=float(cs_cfg["lam_rel"]) * (float(counts[s]) / float(d)),
            shrink_to_identity=bool(cs_cfg["shrink_to_identity"]),
        )
        R_ridge_zp[s] = fit_ridge_linear_operator(
            G_slots[s], M_slots[s], reg_lam=float(zp_cfg["lam_rel"]) * (float(counts[s]) / float(d)),
            shrink_to_identity=bool(zp_cfg["shrink_to_identity"]),
        )
        fitted.append(s)

    rng = np.random.default_rng(911)
    f_arr = np.asarray(fitted, dtype=np.int64)
    sh = rng.permutation(f_arr)
    if np.array_equal(sh, f_arr):
        sh = np.roll(f_arr, 1)
    R_perm = R_proc.copy()
    R_perm[f_arr] = R_proc[sh]

    return {
        "tok_to_slot": tok_to_slot,
        "counts": counts,
        "n_fitted": len(fitted),
        "R_proc": R_proc.astype(np.float32),
        "R_ab": R_ab.astype(np.float32),
        "R_ridge": R_ridge.astype(np.float32),
        "R_ridge_cs": R_ridge_cs.astype(np.float32),
        "R_ridge_zp": R_ridge_zp.astype(np.float32),
        "R_perm": R_perm.astype(np.float32),
        "invariants": {
            "max_orth_err_procrustes": float(f"{max_orthogonality_error(R_proc):.3e}"),
            "max_orth_err_abelian": float(f"{max_orthogonality_error(R_ab):.3e}"),
            "max_commutator_procrustes_top32": round(max_pairwise_commutator(R_proc, 32), 5),
            "max_commutator_abelian_top32": float(f"{max_pairwise_commutator(R_ab, 32):.3e}"),
            "mean_ridge_fixed_fro_norm": round(float(np.mean([np.linalg.norm(R_ridge[s], ord="fro") for s in fitted])), 4),
            "mean_ridge_cs_fro_norm": round(float(np.mean([np.linalg.norm(R_ridge_cs[s], ord="fro") for s in fitted])), 4),
            "mean_ridge_zp_fro_norm": round(float(np.mean([np.linalg.norm(R_ridge_zp[s], ord="fro") for s in fitted])), 4),
            "procrustes_fro_norm": round(math.sqrt(float(d)), 4),
        },
    }


def is_wiki_article_title(txt: str) -> bool:
    """Detect exact WikiText-103 top-level `= Title =` headers while rejecting mid-sentence equations."""
    if not re.match(r"^=\s+[^=].*[^=]\s+=$", txt):
        return False
    inner = txt[1:-1].strip()
    if re.match(r"^\d+(\.\d+)?\s+[a-z]", inner):
        return False
    return True


def group_split_into_wikipedia_articles(toks: np.ndarray, tokenizer: Any) -> List[Dict[str, Any]]:
    """Group `<|endoftext|>` blocks into exact complete top-level Wikipedia articles (zero false splits)."""
    eos_pos = np.flatnonzero(toks == EOS_ID)
    blocks: List[np.ndarray] = []
    s = 0
    for ep in eos_pos.tolist():
        blocks.append(toks[s:ep])
        s = ep + 1
    if s < len(toks):
        blocks.append(toks[s:])

    articles: List[Dict[str, Any]] = []
    cur_blocks: List[Tuple[int, np.ndarray, str]] = []
    cur_title = ""
    for bi, blk in enumerate(blocks):
        txt = tokenizer.decode(blk.tolist()).strip()
        if is_wiki_article_title(txt):
            if cur_blocks:
                articles.append({
                    "title": cur_title,
                    "min_block": cur_blocks[0][0],
                    "max_block": cur_blocks[-1][0],
                    "blocks": cur_blocks,
                    "n_tokens": sum(len(b) for _, b, _ in cur_blocks),
                })
            cur_title = txt
            cur_blocks = [(bi, blk, txt)]
        else:
            if not cur_blocks:
                cur_title = f"preamble_{bi}"
            cur_blocks.append((bi, blk, txt))
    if cur_blocks:
        articles.append({
            "title": cur_title,
            "min_block": cur_blocks[0][0],
            "max_block": cur_blocks[-1][0],
            "blocks": cur_blocks,
            "n_tokens": sum(len(b) for _, b, _ in cur_blocks),
        })
    return articles


def partition_articles_into_20_chunks(articles: List[Dict[str, Any]], n_chunks: int = 20) -> List[List[Dict[str, Any]]]:
    sorted_arts = sorted(articles, key=lambda a: (-a["n_tokens"], a["min_block"]))
    chunks: List[List[Dict[str, Any]]] = [[] for _ in range(n_chunks)]
    loads = [0] * n_chunks
    for art in sorted_arts:
        ci = int(np.argmin(loads))
        chunks[ci].append(art)
        loads[ci] += int(art["n_tokens"])
    return chunks


def extract_chunk_triples(chunk_arts: List[Dict[str, Any]]) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    segs: List[np.ndarray] = []
    p_l, c_l, n_l = [], [], []
    for art in chunk_arts:
        for _, blk, _ in art["blocks"]:
            if len(blk) >= 4:
                segs.append(blk)
                p_l.append(blk[:-2])
                c_l.append(blk[1:-1])
                n_l.append(blk[2:])
    return (
        segs,
        np.concatenate(p_l).astype(np.int64),
        np.concatenate(c_l).astype(np.int64),
        np.concatenate(n_l).astype(np.int64),
    )


def build_lm_queries(
    segs: List[np.ndarray],
    prev_ids: np.ndarray,
    cur_ids: np.ndarray,
    U_out: np.ndarray,
    tok_to_slot: np.ndarray,
    R_uw: np.ndarray | None,
    R_uu: np.ndarray | None,
    *,
    alpha: float,
    rho: float,
    identity_mode: bool = False,
    normalize_rot: bool = False,
) -> np.ndarray:
    N = len(cur_ids)
    d = U_out.shape[1]
    a = np.float32(alpha)
    one_m_a = np.float32(1.0 - alpha)
    if alpha == 0.0:
        return U_out[cur_ids].copy()

    if rho <= 0.0:
        out = np.empty((N, d), dtype=np.float32)
        bs = 8192
        for s0 in range(0, N, bs):
            s1 = min(N, s0 + bs)
            u_cur = U_out[cur_ids[s0:s1]]
            u_prev = U_out[prev_ids[s0:s1]]
            if identity_mode or R_uw is None:
                rot = u_prev
            else:
                sl = tok_to_slot[cur_ids[s0:s1]]
                rot = np.einsum("ni,nij->nj", u_prev, R_uw[sl])
                if normalize_rot:
                    rn = np.linalg.norm(rot, axis=1, keepdims=True)
                    rot = np.where(rn > 1e-12, rot / np.maximum(rn, 1e-12), u_prev)
            q = one_m_a * u_cur + a * rot
            qn = np.linalg.norm(q, axis=1, keepdims=True)
            out[s0:s1] = np.where(qn > 1e-12, q / np.maximum(qn, 1e-12), u_cur)
        return out

    r = np.float32(rho)
    one_m_r = np.float32(1.0 - rho)
    out = np.empty((N, d), dtype=np.float32)
    pos = 0
    for seg in segs:
        L = len(seg)
        if L < 3:
            continue
        s_prev = U_out[int(seg[0])].copy()
        for t in range(1, L - 1):
            w_cur = int(seg[t])
            u_cur = U_out[w_cur]
            if identity_mode or R_uw is None:
                rot_uw = s_prev
            else:
                rot_uw = s_prev @ R_uw[int(tok_to_slot[w_cur])]
                if normalize_rot:
                    nr = float(np.linalg.norm(rot_uw))
                    if nr > 1e-12:
                        rot_uw = rot_uw / nr
            q = one_m_a * u_cur + a * rot_uw
            nq = float(np.linalg.norm(q))
            out[pos] = q / nq if nq > 1e-12 else u_cur
            pos += 1
            if identity_mode or R_uu is None:
                rot_uu = s_prev
            else:
                rot_uu = s_prev @ R_uu[int(tok_to_slot[w_cur])]
                if normalize_rot:
                    nru = float(np.linalg.norm(rot_uu))
                    if nru > 1e-12:
                        rot_uu = rot_uu / nru
            sr = one_m_r * u_cur + r * rot_uu
            ns = float(np.linalg.norm(sr))
            s_prev = sr / ns if ns > 1e-12 else u_cur
    return out


@torch.no_grad()
def score_lm_arm_mps(
    S_pred: np.ndarray,
    targets: np.ndarray,
    W_in_t: torch.Tensor,
    log_uni_t: torch.Tensor,
    beta: float,
    batch_size: int = 1024,
) -> Dict[str, np.ndarray]:
    device = W_in_t.device
    N = len(targets)
    nll_v = np.empty(N, dtype=np.float64)
    t1_v = np.empty(N, dtype=np.float64)
    t5_v = np.empty(N, dtype=np.float64)
    rr_v = np.empty(N, dtype=np.float64)
    bf = float(beta)

    for s0 in range(0, N, batch_size):
        s1 = min(N, s0 + batch_size)
        sb = torch.from_numpy(S_pred[s0:s1]).to(device)
        tb = torch.from_numpy(targets[s0:s1]).to(device)
        logits = bf * (sb @ W_in_t) + log_uni_t.unsqueeze(0)
        lse = torch.logsumexp(logits, dim=1)
        t_log = logits[torch.arange(s1 - s0, device=device), tb]
        ranks = (logits > t_log.unsqueeze(1)).sum(dim=1)
        nll_v[s0:s1] = (lse - t_log).cpu().numpy().astype(np.float64)
        rk = ranks.cpu().numpy().astype(np.float64)
        t1_v[s0:s1] = (rk == 0.0).astype(np.float64)
        t5_v[s0:s1] = (rk < 5.0).astype(np.float64)
        rr_v[s0:s1] = 1.0 / (rk + 1.0)
    return {"nll": nll_v, "top1": t1_v, "top5": t5_v, "mrr": rr_v}


def eval_exact_full50k_count_models(
    train_all: np.ndarray,
    test_prev: np.ndarray,
    test_cur: np.ndarray,
    test_tgt: np.ndarray,
    V: int = 50257,
    discount: float = 0.75,
) -> Dict[str, Any]:
    """
    Exact full-50,257-token symbolic count baselines strictly from `train_all` (119.08M tokens):
      - `symbolic_kn_bigram`: Exact interpolated Kneser-Ney Bigram (D = 0.75)
      - `symbolic_trigram_kn2_backoff`: Interpolated discounted Trigram (D = 0.75) backing off to KN-Bigram
    Verifies exact unit probability sum across 20 diverse contexts (frequent, median, rare) for both!
    """
    t0 = time.perf_counter()
    a1 = train_all[:-1].astype(np.uint64)
    b1 = train_all[1:].astype(np.uint64)
    m1 = (a1 != EOS_ID) & (b1 != EOS_ID)
    bi_keys = (a1[m1] << np.uint64(16)) | b1[m1]
    del a1, b1, m1
    u_bi, c_bi = np.unique(bi_keys, return_counts=True)
    del bi_keys

    bi_left = (u_bi >> np.uint64(16)).astype(np.int64)
    bi_right = (u_bi & np.uint64(0xFFFF)).astype(np.int64)
    cont_in = np.bincount(bi_right, minlength=V).astype(np.float64)
    bi_out_types = np.bincount(bi_left, minlength=V).astype(np.float64)
    bi_out_tot = np.bincount(bi_left, weights=c_bi.astype(np.float64), minlength=V)
    del bi_left, bi_right

    eps_c = 1e-3
    p_cont = (cont_in + eps_c) / float(np.sum(cont_in + eps_c))

    def _lookup(keys_sorted: np.ndarray, vals: np.ndarray, q_keys: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(keys_sorted, q_keys)
        idx_c = np.minimum(idx, len(keys_sorted) - 1)
        return np.where(keys_sorted[idx_c] == q_keys, vals[idx_c], 0)

    q_bi = (test_cur.astype(np.uint64) << np.uint64(16)) | test_tgt.astype(np.uint64)
    c_w1_w2 = _lookup(u_bi, c_bi, q_bi).astype(np.float64)
    denom_w1 = bi_out_tot[test_cur]
    n1_w1 = bi_out_types[test_cur]
    p_kn2 = np.where(
        denom_w1 > 0.0,
        np.maximum(c_w1_w2 - discount, 0.0) / np.maximum(denom_w1, 1.0)
        + (discount * n1_w1 / np.maximum(denom_w1, 1.0)) * p_cont[test_tgt],
        p_cont[test_tgt],
    )
    nll_kn2 = -np.log(np.maximum(p_kn2, 1e-30))

    # Multi-context normalization audit across 20 diverse unigram contexts (frequent, median, rare)!
    active_w = np.flatnonzero(bi_out_tot > 0)
    ord_w = active_w[np.argsort(bi_out_tot[active_w])[::-1]]
    sample_w = [int(ord_w[i]) for i in np.linspace(0, len(ord_w) - 1, 20, dtype=int)]
    v_grid = np.arange(V, dtype=np.uint64)
    kn2_errs = []
    for w_chk in sample_w:
        q_chk = (np.uint64(w_chk) << np.uint64(16)) | v_grid
        c_chk = _lookup(u_bi, c_bi, q_chk).astype(np.float64)
        p_chk = np.maximum(c_chk - discount, 0.0) / bi_out_tot[w_chk] + (discount * bi_out_types[w_chk] / bi_out_tot[w_chk]) * p_cont
        kn2_errs.append(abs(float(np.sum(p_chk)) - 1.0))

    # Exact interpolated discounted trigram backing off to KN-Bigram
    q_ctx = (test_prev.astype(np.uint64) << np.uint64(16)) | test_cur.astype(np.uint64)
    uniq_test_ctx = np.unique(q_ctx)
    p_tr = train_all[:-2].astype(np.uint64)
    m_tr = train_all[1:-1].astype(np.uint64)
    n_tr = train_all[2:].astype(np.uint64)
    v_tr = (p_tr != EOS_ID) & (m_tr != EOS_ID) & (n_tr != EOS_ID)
    p_tr, m_tr, n_tr = p_tr[v_tr], m_tr[v_tr], n_tr[v_tr]
    del v_tr

    kept_tri: List[np.ndarray] = []
    chunk = 5_000_000
    for s0 in range(0, len(p_tr), chunk):
        s1 = min(len(p_tr), s0 + chunk)
        ctx_c = (p_tr[s0:s1] << np.uint64(16)) | m_tr[s0:s1]
        pos = np.searchsorted(uniq_test_ctx, ctx_c)
        pos_c = np.minimum(pos, len(uniq_test_ctx) - 1)
        hit = uniq_test_ctx[pos_c] == ctx_c
        if np.any(hit):
            kept_tri.append((ctx_c[hit] << np.uint64(16)) | n_tr[s0:s1][hit])
    del p_tr, m_tr, n_tr

    all_kept = np.concatenate(kept_tri) if kept_tri else np.empty(0, dtype=np.uint64)
    u_tri, c_tri = np.unique(all_kept, return_counts=True)
    del all_kept, kept_tri

    tri_ctx = u_tri >> np.uint64(16)
    ctx_idx = np.searchsorted(uniq_test_ctx, tri_ctx)
    n_ctx = len(uniq_test_ctx)
    tri_ctx_tot = np.bincount(ctx_idx, weights=c_tri.astype(np.float64), minlength=n_ctx)
    tri_ctx_types = np.bincount(ctx_idx, minlength=n_ctx).astype(np.float64)

    q_tri = (q_ctx << np.uint64(16)) | test_tgt.astype(np.uint64)
    c_w012 = _lookup(u_tri, c_tri, q_tri).astype(np.float64) if len(u_tri) > 0 else np.zeros(len(q_tri))
    q_ctx_i = np.searchsorted(uniq_test_ctx, q_ctx)
    denom_01 = tri_ctx_tot[q_ctx_i]
    n1_01 = tri_ctx_types[q_ctx_i]
    p_tri = np.where(
        denom_01 > 0.0,
        np.maximum(c_w012 - discount, 0.0) / np.maximum(denom_01, 1.0)
        + (discount * n1_01 / np.maximum(denom_01, 1.0)) * p_kn2,
        p_kn2,
    )
    nll_tri = -np.log(np.maximum(p_tri, 1e-30))

    # Multi-context normalization audit across 20 diverse bigram contexts (frequent, median, rare)!
    active_c = np.flatnonzero(tri_ctx_tot > 0)
    ord_c = active_c[np.argsort(tri_ctx_tot[active_c])[::-1]]
    sample_c = [int(ord_c[i]) for i in np.linspace(0, len(ord_c) - 1, 20, dtype=int)]
    tri_errs = []
    for ci in sample_c:
        ctx_chk = uniq_test_ctx[ci]
        w1_chk = int(ctx_chk & np.uint64(0xFFFF))
        q_bi_c = (np.uint64(w1_chk) << np.uint64(16)) | v_grid
        c_bi_c = _lookup(u_bi, c_bi, q_bi_c).astype(np.float64)
        p_kn2_v = np.maximum(c_bi_c - discount, 0.0) / bi_out_tot[w1_chk] + (discount * bi_out_types[w1_chk] / bi_out_tot[w1_chk]) * p_cont
        q_tri_c = (ctx_chk << np.uint64(16)) | v_grid
        c_tri_c = _lookup(u_tri, c_tri, q_tri_c).astype(np.float64)
        p_tri_v = np.maximum(c_tri_c - discount, 0.0) / tri_ctx_tot[ci] + (discount * tri_ctx_types[ci] / tri_ctx_tot[ci]) * p_kn2_v
        tri_errs.append(abs(float(np.sum(p_tri_v)) - 1.0))

    return {
        "nll_kn2": nll_kn2,
        "nll_tri": nll_tri,
        "kn2_max_norm_err_20ctx": float(f"{max(kn2_errs):.3e}"),
        "tri_max_norm_err_20ctx": float(f"{max(tri_errs):.3e}"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def extract_clean_sentences_from_articles(
    articles: List[Dict[str, Any]],
    tokenizer: Any,
    n_want: int,
    *,
    stratified: bool = True,
    min_toks: int = 10,
    max_toks: int = 32,
    exclude_texts: set[str] | None = None,
) -> Tuple[List[Tuple[str, List[int], str]], Dict[str, Any]]:
    seen = set(exclude_texts) if exclude_texts else set()
    per_art: List[Tuple[str, int, List[Tuple[str, List[int], str]]]] = []

    for art in articles:
        a_sents: List[Tuple[str, List[int], str]] = []
        for _, _, txt in art["blocks"]:
            for line in txt.splitlines():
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
                        a_sents.append((s, ids, art["title"]))
        if a_sents:
            per_art.append((art["title"], art["min_block"], a_sents))

    out: List[Tuple[str, List[int], str]] = []
    used_arts: set[str] = set()
    if stratified:
        ptrs = [0] * len(per_art)
        while len(out) < n_want:
            progressed = False
            for idx_a, (title, _, lst) in enumerate(per_art):
                if ptrs[idx_a] < len(lst):
                    out.append(lst[ptrs[idx_a]])
                    ptrs[idx_a] += 1
                    used_arts.add(title)
                    progressed = True
                    if len(out) >= n_want:
                        break
            if not progressed:
                break
    else:
        for title, _, lst in per_art:
            for item in lst:
                out.append(item)
                used_arts.add(title)
                if len(out) >= n_want:
                    break
            if len(out) >= n_want:
                break

    meta = {
        "n_sentences": len(out),
        "n_distinct_articles": len(used_arts),
        "min_block_idx": min((mb for t, mb, _ in per_art if t in used_arts), default=-1),
        "endoftext_count": sum(1 for s, _, _ in out if "<|endoftext|>" in s),
    }
    return out, meta


@torch.no_grad()
def extract_llm_sentence_embeddings_grouped(
    groups: Dict[str, List[str]],
    model_path: Path,
    layer_indices: List[int],
    batch_size: int = 32,
    norm_diag_group: str = "test",
) -> Tuple[Dict[str, Dict[int, np.ndarray]], Dict[int, Dict[str, float]]]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(str(model_path), local_files_only=True, dtype=torch.float32).to(device)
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
                        rv = n2d[:, 1:][m2d[:, 1:]]
                        if rv.size > 0:
                            rest_norms[li].append(float(np.mean(rv)))
                h_u = h_f / norms.clamp_min(1e-8)
                pooled = (h_u * mask_f).sum(dim=1) / denom
                bufs[li].append(pooled.cpu().numpy().astype(np.float64))
        out_all[gname] = {li: np.vstack(bufs[li]) for li in layer_indices}

    norm_diag = {}
    for li in layer_indices:
        m0 = float(np.mean(tok0_norms[li])) if tok0_norms[li] else 0.0
        mr = float(np.mean(rest_norms[li])) if rest_norms[li] else 0.0
        norm_diag[li] = {
            "mean_tok0_l2_norm": round(m0, 2),
            "mean_rest_l2_norm": round(mr, 2),
            "tok0_to_rest_ratio": round(m0 / max(mr, 1e-12), 2),
        }
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return out_all, norm_diag


def eval_procrustes_retrieval(
    Z_tr: np.ndarray, Z_te: np.ndarray, H_tr: np.ndarray, H_te: np.ndarray, d_proj: int = 256
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray, Any]:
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
    return (
        {
            "top1": round(float(np.mean(top1)), 6),
            "top10": round(float(np.mean(top10)), 6),
            "mrr": round(float(np.mean(mrr)), 6),
            "mean_cos": round(float(np.mean(diag)), 6),
        },
        top1,
        top10,
        mrr,
        chart,
    )


def eval_2x2_match(A_src: np.ndarray, B_src: np.ndarray, A_tgt: np.ndarray, B_tgt: np.ndarray) -> np.ndarray:
    """Exact 2x2 paired matching indicator (returns 0.5 on exact floating ties < 1e-12)."""
    margin = np.sum((A_src - B_src) * (A_tgt - B_tgt), axis=1)
    return np.where(np.abs(margin) <= 1e-12, 0.5, (margin > 0.0).astype(np.float64))


def eval_2x2_shift_removed(A_src: np.ndarray, B_src: np.ndarray, A_tgt: np.ndarray, B_tgt: np.ndarray) -> np.ndarray:
    """
    Leave-one-out mean-shift-removed 2x2 match score (closes Fable R1 P1-5!):
    Removes the LOO mean pair-difference vector mu_D^(-i) in BOTH source and target spaces
    before evaluating <(da_i - mu_src^(-i)), (dt_i - mu_tgt^(-i))> > 0, isolating pair-specific
    compositional direction from any shared global shift vector!
    """
    ds = A_src - B_src
    dt = A_tgt - B_tgt
    n = len(ds)
    if n <= 1:
        return eval_2x2_match(A_src, B_src, A_tgt, B_tgt)
    sum_s = np.sum(ds, axis=0, keepdims=True)
    sum_t = np.sum(dt, axis=0, keepdims=True)
    mu_s_loo = (sum_s - ds) / float(n - 1)
    mu_t_loo = (sum_t - dt) / float(n - 1)
    ds_c = ds - mu_s_loo
    dt_c = dt - mu_t_loo
    # If original pair difference is identically 0 (e.g. BOW `cc_mean`), exact tie = 0.5!
    zero_src = np.linalg.norm(ds, axis=1) <= 1e-12
    margin = np.sum(ds_c * dt_c, axis=1)
    return np.where(zero_src | (np.abs(margin) <= 1e-12), 0.5, (margin > 0.0).astype(np.float64))


def main() -> None:
    t_all = time.perf_counter()
    run_started_utc = datetime.now(timezone.utc).isoformat()
    print(f"[{run_started_utc}] === Unified 50K Coherence Capital Atlas x Organ 4 Procrustes Gauge Benchmark (v2.1.0) ===", flush=True)

    cal = json.loads(CAL_JSON.read_text())
    assert cal["splits_used"] == ["train", "val"]
    hp = cal["locked_hyperparameters"]
    reg_lam_proc = float(hp["reg_lam_proc"])
    reg_lam_ridge_fixed = float(hp["reg_lam_ridge_fixed"])
    cs_cfg = hp["ridge_count_scaled_opt"]
    zp_cfg = hp["ridge_zero_prior_opt"]
    rho_state_proc = float(hp["rho_state_proc"])
    alpha_lm_proc = float(hp["alpha_lm_proc"])
    alpha_sent = float(hp["alpha_sent_unsupervised"])
    gamma_nem = float(hp["gamma_nem"])
    relax_steps = int(hp["relax_steps"])
    per_arm_alpha: Dict[str, float] = {k: float(v) for k, v in hp["per_arm_alpha"].items()}
    per_arm_beta: Dict[str, float] = {k: float(v) for k, v in hp["per_arm_beta"].items()}
    print(
        f"Loaded v2.0.0 val calibration: lam_proc={reg_lam_proc}, lam_ridge={reg_lam_ridge_fixed}, "
        f"cs={cs_cfg}, zp={zp_cfg}, rho={rho_state_proc}, alpha_proc={alpha_lm_proc}, gamma_nem={gamma_nem}",
        flush=True,
    )

    # =========================================================================
    # PILLAR 1: Fair True R_super NPD Folding (20 Fresh Disjoint Seeds)
    # =========================================================================
    t_p1 = time.perf_counter()
    print("\n--- Pillar 1: Fair True R_super NPD Folding + Signed Commuting Abelian Control (20 seeds) ---", flush=True)
    p1_res = run_pillar1_20_seeds(FRESH_SEEDS_P1, max_workers=6)
    p1_res["elapsed_s"] = round(time.perf_counter() - t_p1, 2)
    comb = p1_res["summary"]["combined"]
    for a in ("npd_r_super_applied", "npd_span_deletion_with_z_super", "npd_span_deletion_only", "flat_unfolded_gauge", "abelian_commuting_signed"):
        print(
            f"  [P1 {a:<30}] OutRole={comb[a]['outer_role_acc']['mean']*100:5.2f}% | "
            f"OutPol={comb[a]['outer_polarity_acc']['mean']*100:5.2f}% | OutJoint={comb[a]['outer_joint_acc']['mean']*100:5.2f}% | "
            f"InRole={comb[a]['inner_role_acc']['mean']*100:5.2f}% | JointAll={comb[a]['joint_all_exact_acc']['mean']*100:5.2f}%",
            flush=True,
        )
    for cid, st in p1_res["paired_contrasts"].items():
        print(f"  [P1 Contrast] {cid:<42} d={st['delta_mean']*100:+6.2f} pp W/T/L={st['wins']}/{st['ties']}/{st['losses']} p_holm6={st['p_holm6']:.2e}", flush=True)

    # =========================================================================
    # Load Cached 50K Atlas & Solve Matched Operator Banks
    # =========================================================================
    print("\n--- Loading 50K CC_dirJW_p0.5 Atlas & Solving Matched Operator Banks ---", flush=True)
    atlas = np.load(CACHE_DIR / "cc_dirjw_p05_80st_s911.npz")
    Z_concat = atlas["Z_concat"].astype(np.float32)
    U_out = atlas["U_out"].astype(np.float32)
    W_in = atlas["W_in"].astype(np.float32)
    V, d = U_out.shape

    bank_uw = solve_full_bank_from_cached_stats(CACHE_DIR / "wt103_trigram_stats_k2000_uw.npz", reg_lam_proc, reg_lam_ridge_fixed, cs_cfg, zp_cfg)
    bank_uu = solve_full_bank_from_cached_stats(CACHE_DIR / "wt103_trigram_stats_k2000_uu.npz", reg_lam_proc, reg_lam_ridge_fixed, cs_cfg, zp_cfg)
    bank_ww = solve_full_bank_from_cached_stats(CACHE_DIR / "wt103_trigram_stats_k2000_ww.npz", reg_lam_proc, reg_lam_ridge_fixed, cs_cfg, zp_cfg)

    toks_dict = torch.load(TOK_PATH, map_location="cpu", weights_only=False)
    train_all = toks_dict["train"].numpy().astype(np.int32)
    val_all = toks_dict["val"].numpy().astype(np.int32)
    test_all = toks_dict["test"].numpy().astype(np.int32)
    gpt2_tok = AutoTokenizer.from_pretrained(str(GPT2_SNAP), local_files_only=True)

    train_uni_counts = np.bincount(train_all, minlength=V).astype(np.int64)
    uni_no_eos = train_uni_counts.copy()
    uni_no_eos[EOS_ID] = 0
    log_uni = np.log((uni_no_eos.astype(np.float64) + 1.0) / float(uni_no_eos.sum() + V)).astype(np.float32)

    # =========================================================================
    # PILLAR 2: Full 50,257-Token WikiText-103 LM (Exact 60 Articles -> 20 Disjoint Chunks)
    # =========================================================================
    t_p2 = time.perf_counter()
    print("\n--- Pillar 2: Full 50,257-Token WikiText-103 LM (60 Real Articles -> 20 Disjoint Chunks) ---", flush=True)
    test_articles = group_split_into_wikipedia_articles(test_all, gpt2_tok)
    test_chunks = partition_articles_into_20_chunks(test_articles, n_chunks=20)
    assert len(test_articles) == 60, f"Expected 60 real Wikipedia articles in test, got {len(test_articles)}"
    assert sum(len(c) for c in test_chunks) == len(test_articles)

    chunk_data = [extract_chunk_triples(c) for c in test_chunks]
    chunk_lens = [int(len(cd[3])) for cd in chunk_data]
    chunk_art_counts = [int(len(c)) for c in test_chunks]
    chunk_offsets = np.cumsum([0] + chunk_lens)
    all_segs = [seg for cd in chunk_data for seg in cd[0]]
    all_prev = np.concatenate([cd[1] for cd in chunk_data])
    all_cur = np.concatenate([cd[2] for cd in chunk_data])
    all_tgt = np.concatenate([cd[3] for cd in chunk_data])
    in_k_mask = bank_uw["tok_to_slot"][all_cur] < 2000
    print(
        f"Exact test articles={len(test_articles)} -> 20 disjoint chunks (0 split articles) | "
        f"transitions={len(all_tgt):,} (min/max chunk={min(chunk_lens):,}/{max(chunk_lens):,})",
        flush=True,
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    W_in_t = torch.from_numpy(W_in.T.copy()).to(device)
    log_uni_t = torch.from_numpy(log_uni.copy()).to(device)
    C_cov_w = (W_in.astype(np.float64).T @ W_in.astype(np.float64)) / float(V)

    lm_arms_spec = [
        ("static_cc_atlas", None, None, per_arm_alpha["static_cc_atlas"], 0.0, True, False),
        ("identity_op_val_alpha", None, None, per_arm_alpha["identity_op_val_alpha"], 0.0, True, False),
        ("identity_op_matched_alpha", None, None, per_arm_alpha["identity_op_matched_alpha"], rho_state_proc, True, False),
        ("permuted_op_null", bank_uw["R_perm"], bank_uu["R_perm"], per_arm_alpha["permuted_op_null"], rho_state_proc, False, False),
        ("abelian_torus_op", bank_uw["R_ab"], bank_uu["R_ab"], per_arm_alpha["abelian_torus_op"], 0.0, False, False),
        ("procrustes_O128_gauge", bank_uw["R_proc"], bank_uu["R_proc"], per_arm_alpha["procrustes_O128_gauge"], rho_state_proc, False, False),
        ("ridge_linear_raw", bank_uw["R_ridge"], None, per_arm_alpha["ridge_linear_raw"], 0.0, False, False),
        ("ridge_linear_unit_rot", bank_uw["R_ridge"], None, per_arm_alpha["ridge_linear_unit_rot"], 0.0, False, True),
        ("ridge_count_scaled_opt", bank_uw["R_ridge_cs"], None, per_arm_alpha["ridge_count_scaled_opt"], 0.0, False, bool(cs_cfg["normalize_rot"])),
        ("ridge_zero_prior_opt", bank_uw["R_ridge_zp"], None, per_arm_alpha["ridge_zero_prior_opt"], 0.0, False, bool(zp_cfg["normalize_rot"])),
    ]

    p2_arms: Dict[str, Any] = {}
    p2_chunk_nlls: Dict[str, np.ndarray] = {}
    S_proc_test = None
    beta_proc_ref = per_arm_beta["procrustes_O128_gauge"]
    mps_cpu64_parity: Dict[str, Dict[str, float]] = {}

    def _summarize_lm_vectors(sc: Dict[str, np.ndarray], alpha_used: float, beta_used: float, matched_beta_nll: float | None = None) -> Tuple[Dict[str, Any], np.ndarray]:
        c_nlls = np.array(
            [float(np.mean(sc["nll"][chunk_offsets[i] : chunk_offsets[i + 1]])) for i in range(20)],
            dtype=np.float64,
        )
        nll_all = float(np.mean(sc["nll"]))
        nll_ink = float(np.mean(sc["nll"][in_k_mask]))
        nll_tail = float(np.mean(sc["nll"][~in_k_mask]))
        rec = {
            "alpha_val_locked": alpha_used,
            "beta_val_locked": beta_used,
            "nll_overall": round(nll_all, 6),
            "ppl_overall": round(math.exp(nll_all), 2),
            "chunk_nll_mean": round(float(np.mean(c_nlls)), 6),
            "chunk_nll_std": round(float(np.std(c_nlls, ddof=1)), 6),
            "chunk_ppl_mean": round(float(np.mean(np.exp(c_nlls))), 2),
            "nll_in_top2000_ops": round(nll_ink, 6),
            "ppl_in_top2000_ops": round(math.exp(nll_ink), 2),
            "nll_tail_fallback": round(nll_tail, 6),
            "ppl_tail_fallback": round(math.exp(nll_tail), 2),
            "top1": round(float(np.mean(sc["top1"])), 6),
            "top5": round(float(np.mean(sc["top5"])), 6),
            "mrr": round(float(np.mean(sc["mrr"])), 6),
            "per_chunk_nll": [round(float(x), 6) for x in c_nlls],
        }
        if matched_beta_nll is not None:
            rec["nll_at_matched_proc_beta"] = round(matched_beta_nll, 6)
            rec["ppl_at_matched_proc_beta"] = round(math.exp(matched_beta_nll), 2)
        return rec, c_nlls

    for name, ruw, ruu, al, rh, idm, nrot in lm_arms_spec:
        Sq = build_lm_queries(
            all_segs, all_prev, all_cur, U_out, bank_uw["tok_to_slot"], ruw, ruu,
            alpha=al, rho=rh, identity_mode=idm, normalize_rot=nrot,
        )
        if name == "procrustes_O128_gauge":
            S_proc_test = Sq
        b_arm = per_arm_beta[name]
        sc = score_lm_arm_mps(Sq, all_tgt, W_in_t, log_uni_t, beta=b_arm)

        # Multi-arm MPS float32 vs CPU float64 parity audit (mean AND max per-token diff on first 2,048 tokens!)
        if name in ("static_cc_atlas", "procrustes_O128_gauge", "ridge_count_scaled_opt"):
            logits64 = float(b_arm) * (Sq[:2048].astype(np.float64) @ W_in.astype(np.float64).T) + log_uni.astype(np.float64)[None, :]
            rm = np.max(logits64, axis=1, keepdims=True)
            lse64 = rm[:, 0] + np.log(np.sum(np.exp(logits64 - rm), axis=1))
            nll64_vec = lse64 - logits64[np.arange(2048), all_tgt[:2048]]
            mps_cpu64_parity[name] = {
                "abs_mean_nll_diff_2048": float(f"{abs(float(np.mean(sc['nll'][:2048])) - float(np.mean(nll64_vec))):.3e}"),
                "max_token_nll_diff_2048": float(f"{float(np.max(np.abs(sc['nll'][:2048] - nll64_vec))):.3e}"),
            }

        mb_nll = float(np.mean(sc["nll"])) if abs(b_arm - beta_proc_ref) <= 1e-6 else float(
            np.mean(score_lm_arm_mps(Sq, all_tgt, W_in_t, log_uni_t, beta=beta_proc_ref)["nll"])
        )
        rec, c_nlls = _summarize_lm_vectors(sc, al, b_arm, mb_nll)
        p2_arms[name] = rec
        p2_chunk_nlls[name] = c_nlls
        print(
            f"  [P2 {name:<26}] a={al:.2f} b={b_arm:4.1f} | NLL={rec['nll_overall']:.4f} PPL={rec['ppl_overall']:7.2f} "
            f"(matched_b={rec['ppl_at_matched_proc_beta']:7.2f}) | T1={rec['top1']*100:5.2f}% MRR={rec['mrr']:.4f}",
            flush=True,
        )

    # Spherical nematic relaxation arm with full informative diagnostics (closes P1-4!)
    assert S_proc_test is not None
    rel_diag = relax_spherical_nematic_batch_diagnostics(S_proc_test, C_cov_w, gamma_nem=gamma_nem, steps=relax_steps, eta_init=0.25)
    b_rel = per_arm_beta["procrustes_O128_plus_relax"]
    sc_rel = score_lm_arm_mps(rel_diag["Z"].astype(np.float32), all_tgt, W_in_t, log_uni_t, beta=b_rel)
    sc_rel_mb = sc_rel if abs(b_rel - beta_proc_ref) <= 1e-6 else score_lm_arm_mps(rel_diag["Z"].astype(np.float32), all_tgt, W_in_t, log_uni_t, beta=beta_proc_ref)
    rec_rel, c_nlls_rel = _summarize_lm_vectors(sc_rel, alpha_lm_proc, b_rel, float(np.mean(sc_rel_mb["nll"])))
    rec_rel["gamma_nem"] = gamma_nem
    rec_rel["relax_diagnostics"] = {
        "frac_rows_moved": round(rel_diag["frac_rows_moved"], 6),
        "mean_displacement": round(rel_diag["mean_displacement"], 6),
        "steps_accepted": rel_diag["steps_accepted"],
        "backtrack_rejections": rel_diag["backtrack_rejections"],
        "mean_energy_init": round(rel_diag["mean_energy_init"], 6),
        "mean_energy_final": round(rel_diag["mean_energy_final"], 6),
        "mean_energy_drop": round(rel_diag["mean_energy_drop"], 8),
        "mean_grad_norm_init": round(rel_diag["mean_grad_norm_init"], 6),
        "mean_grad_norm_final": round(rel_diag["mean_grad_norm_final"], 6),
        "max_unit_norm_err": float(f"{rel_diag['max_unit_norm_err']:.3e}"),
    }
    p2_arms["procrustes_O128_plus_relax"] = rec_rel
    p2_chunk_nlls["procrustes_O128_plus_relax"] = c_nlls_rel
    print(
        f"  [P2 {'procrustes_O128_plus_relax':<26}] g={gamma_nem:4.1f} b={b_rel:4.1f} | PPL={rec_rel['ppl_overall']:7.2f} | "
        f"moved={rel_diag['frac_rows_moved']*100:.1f}% gnorm={rel_diag['mean_grad_norm_init']:.4f}->{rel_diag['mean_grad_norm_final']:.4f}",
        flush=True,
    )

    # Exact full-50K symbolic count references
    nll_uni = -log_uni.astype(np.float64)[all_tgt]
    c_uni = np.array([float(np.mean(nll_uni[chunk_offsets[i] : chunk_offsets[i + 1]])) for i in range(20)])
    p2_arms["symbolic_unigram_prior"] = {
        "nll_overall": round(float(np.mean(nll_uni)), 6),
        "ppl_overall": round(math.exp(float(np.mean(nll_uni))), 2),
        "chunk_nll_mean": round(float(np.mean(c_uni)), 6),
        "chunk_nll_std": round(float(np.std(c_uni, ddof=1)), 6),
        "per_chunk_nll": [round(float(x), 6) for x in c_uni],
    }

    kn_res = eval_exact_full50k_count_models(train_all, all_prev, all_cur, all_tgt, V=V, discount=0.75)
    for kname, nvec in [("symbolic_kn_bigram", kn_res["nll_kn2"]), ("symbolic_trigram_kn2_backoff", kn_res["nll_tri"])]:
        ck = np.array([float(np.mean(nvec[chunk_offsets[i] : chunk_offsets[i + 1]])) for i in range(20)])
        p2_arms[kname] = {
            "nll_overall": round(float(np.mean(nvec)), 6),
            "ppl_overall": round(math.exp(float(np.mean(nvec))), 2),
            "chunk_nll_mean": round(float(np.mean(ck)), 6),
            "chunk_nll_std": round(float(np.std(ck, ddof=1)), 6),
            "nll_in_top2000_ops": round(float(np.mean(nvec[in_k_mask])), 6),
            "ppl_in_top2000_ops": round(math.exp(float(np.mean(nvec[in_k_mask]))), 2),
            "per_chunk_nll": [round(float(x), 6) for x in ck],
        }
        p2_chunk_nlls[kname] = ck
        print(f"  [P2 {kname:<28}] NLL={p2_arms[kname]['nll_overall']:.4f} PPL={p2_arms[kname]['ppl_overall']:7.2f}", flush=True)

    # Exact 2^20 DP Wilcoxon + Holm-10 adjusted chunk-level contrasts across all 20 disjoint chunks!
    p2_contrast_specs = [
        ("procrustes_vs_static_cc", "procrustes_O128_gauge", "static_cc_atlas"),
        ("procrustes_vs_identity_val_alpha", "procrustes_O128_gauge", "identity_op_val_alpha"),
        ("procrustes_vs_identity_matched_alpha", "procrustes_O128_gauge", "identity_op_matched_alpha"),
        ("procrustes_vs_permuted_null", "procrustes_O128_gauge", "permuted_op_null"),
        ("procrustes_vs_abelian_torus", "procrustes_O128_gauge", "abelian_torus_op"),
        ("procrustes_vs_ridge_raw", "procrustes_O128_gauge", "ridge_linear_raw"),
        ("procrustes_vs_ridge_unit_rot", "procrustes_O128_gauge", "ridge_linear_unit_rot"),
        ("procrustes_vs_ridge_count_scaled", "procrustes_O128_gauge", "ridge_count_scaled_opt"),
        ("procrustes_vs_ridge_zero_prior", "procrustes_O128_gauge", "ridge_zero_prior_opt"),
        ("procrustes_relax_vs_procrustes", "procrustes_O128_plus_relax", "procrustes_O128_gauge"),
    ]
    p2_raw_ps = []
    p2_contrasts: Dict[str, Any] = {}
    for cid, a_arm, b_arm in p2_contrast_specs:
        diff = p2_chunk_nlls[b_arm] - p2_chunk_nlls[a_arm]
        p_2s = exact_wilcoxon_signed_rank_two_sided(diff)
        p2_raw_ps.append(p_2s)
        p2_contrasts[cid] = {
            "delta_nll_reduction": round(float(np.mean(diff)), 6),
            "delta_ppl": round(p2_arms[a_arm]["ppl_overall"] - p2_arms[b_arm]["ppl_overall"], 2),
            "wins_a_better": int(np.sum(diff > 1e-12)),
            "losses_b_better": int(np.sum(diff < -1e-12)),
            "p_wilcoxon_exact_2s": float(f"{p_2s:.3e}"),
        }
    for (cid, _, _), ph in zip(p2_contrast_specs, holm_adjust(p2_raw_ps)):
        p2_contrasts[cid]["p_holm10"] = float(f"{ph:.3e}")

    p2_res = {
        "n_articles_test": len(test_articles),
        "n_disjoint_chunks": 20,
        "chunk_article_counts": chunk_art_counts,
        "chunk_transition_counts": chunk_lens,
        "total_eval_transitions": int(len(all_tgt)),
        "top2000_op_coverage": round(float(np.mean(in_k_mask)), 6),
        "mps_vs_cpu64_parity_2048": mps_cpu64_parity,
        "kn2_max_norm_err_20ctx": kn_res["kn2_max_norm_err_20ctx"],
        "tri_kn2_backoff_max_norm_err_20ctx": kn_res["tri_max_norm_err_20ctx"],
        "arms": p2_arms,
        "paired_contrasts_20chunks": p2_contrasts,
        "elapsed_s": round(time.perf_counter() - t_p2, 2),
    }

    del train_all, W_in_t, log_uni_t
    if device.type == "mps":
        torch.mps.empty_cache()

    # =========================================================================
    # PILLARS 3 & 4: Exact 33-Article Post-1202 Holdout + 160 Compositional Probes
    # =========================================================================
    print("\n--- Pillars 3 & 4: 33-Article Post-1202 Holdout + Canonical-Stratum Compositional Probes ---", flush=True)
    val_articles = group_split_into_wikipedia_articles(val_all, gpt2_tok)
    val_sents_raw, val_s_meta = extract_clean_sentences_from_articles(val_articles, gpt2_tok, n_want=800, stratified=True)
    val_texts = [s for s, _, _ in val_sents_raw]
    val_ids_list = [ids for _, ids, _ in val_sents_raw]

    fresh_articles = [a for a in test_articles if a["min_block"] >= 1203]
    assert len(fresh_articles) == 33, f"Expected 33 complete post-1202 test articles, got {len(fresh_articles)}"
    test_sents_raw, test_s_meta = extract_clean_sentences_from_articles(
        fresh_articles, gpt2_tok, n_want=400, stratified=True, exclude_texts=set(val_texts)
    )
    test_texts = [s for s, _, _ in test_sents_raw]
    test_ids_list = [ids for _, ids, _ in test_sents_raw]
    test_art_ids = [art_t for _, _, art_t in test_sents_raw]
    test_rev_ids_list = [list(reversed(ids)) for ids in test_ids_list]
    test_rev_texts = [gpt2_tok.decode(ids) for ids in test_rev_ids_list]
    print(
        f"Val compass: {val_s_meta['n_sentences']} sents / {val_s_meta['n_distinct_articles']} articles | "
        f"Post-1202 Test: {test_s_meta['n_sentences']} sents / {test_s_meta['n_distinct_articles']} articles (min_block={test_s_meta['min_block_idx']})",
        flush=True,
    )

    # Pillar 4 probes kept in canonical (a, b) orientation per stratum so per-stratum LOO
    # mean-shift removal actually removes any shared template shift (closes Fable R2-P2-1!).
    # Note: raw 2x2 match <(pa-pb),(ta-tb)> > 0 and centered sep are identically swap-invariant.
    role_pairs = build_role_swap_pairs()
    neg_pairs = build_direct_negation_pairs()
    pol_triplets = build_polarity_inversion_triplets()

    # Punctuation-normalized overlap audit between all 350 probe strings and WikiText-103 val & test (closes R2-P2-9!)
    def _norm_alnum(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    all_probe_strs = (
        [p["a"] for p in role_pairs] + [p["b"] for p in role_pairs]
        + [p["pos"] for p in neg_pairs] + [p["neg"] for p in neg_pairs]
        + [p["pos"] for p in pol_triplets] + [p["neg_pos"] for p in pol_triplets] + [p["ant"] for p in pol_triplets]
    )
    wt_val_text_norm = _norm_alnum(gpt2_tok.decode(val_all.tolist()))
    wt_test_text_norm = _norm_alnum(gpt2_tok.decode(test_all.tolist()))
    probe_val_hits = sum(1 for s in all_probe_strs if _norm_alnum(s) in wt_val_text_norm)
    probe_test_hits = sum(1 for s in all_probe_strs if _norm_alnum(s) in wt_test_text_norm)
    print(
        f"Pillar 4 probe overlap check (punctuation-normalized, n={len(all_probe_strs)}) vs WikiText-103 val/test: "
        f"{probe_val_hits} / {probe_test_hits} hits",
        flush=True,
    )

    role_a_txt = [p["a"] for p in role_pairs]
    role_b_txt = [p["b"] for p in role_pairs]
    neg_pos_txt = [p["pos"] for p in neg_pairs]
    neg_neg_txt = [p["neg"] for p in neg_pairs]
    pol_pos_txt = [p["pos"] for p in pol_triplets]
    pol_neg_txt = [p["neg_pos"] for p in pol_triplets]
    pol_ant_txt = [p["ant"] for p in pol_triplets]

    role_a_ids = [gpt2_tok.encode(s, add_special_tokens=False) for s in role_a_txt]
    role_b_ids = [gpt2_tok.encode(s, add_special_tokens=False) for s in role_b_txt]
    neg_pos_ids = [gpt2_tok.encode(s, add_special_tokens=False) for s in neg_pos_txt]
    neg_neg_ids = [gpt2_tok.encode(s, add_special_tokens=False) for s in neg_neg_txt]
    pol_pos_ids = [gpt2_tok.encode(s, add_special_tokens=False) for s in pol_pos_txt]
    pol_neg_ids = [gpt2_tok.encode(s, add_special_tokens=False) for s in pol_neg_txt]
    pol_ant_ids = [gpt2_tok.encode(s, add_special_tokens=False) for s in pol_ant_txt]

    llm_groups = {
        "val": val_texts, "test": test_texts, "test_rev": test_rev_texts,
        "role_a": role_a_txt, "role_b": role_b_txt,
        "neg_pos": neg_pos_txt, "neg_neg": neg_neg_txt,
        "pol_pos": pol_pos_txt, "pol_neg": pol_neg_txt, "pol_ant": pol_ant_txt,
    }
    print("Extracting frozen GPT-2 (L6, L12) & Qwen2.5-1.5B (L14) spherical hidden states...", flush=True)
    gpt2_h, gpt2_nd = extract_llm_sentence_embeddings_grouped(llm_groups, GPT2_SNAP, [6, 12], batch_size=32)
    qwen_h, qwen_nd = extract_llm_sentence_embeddings_grouped(llm_groups, QWEN_SNAP, [14], batch_size=16)

    U64 = U_out.astype(np.float64)
    W64 = W_in.astype(np.float64)
    Z64 = Z_concat.astype(np.float64)
    slot_map = bank_uu["tok_to_slot"]

    def _embed_list(ids_list: List[List[int]], composer: str) -> np.ndarray:
        if composer == "cc_mean":
            return np.vstack([embed_sentence_coherence_capital(ids, Z64, mode="mean") for ids in ids_list])
        if composer == "cc_ordered_uv_unif":
            return np.vstack([embed_sentence_coherence_capital(ids, Z64, U_out=U64, W_in=W64, mode="ordered_uv_phase") for ids in ids_list])
        if composer == "cc_identity_recurrent":
            return np.vstack([transport_sentence_bidirectional_gauge(ids, U64, W64, None, None, None, alpha_gauge=alpha_sent, pool="mean", identity_mode=True) for ids in ids_list])
        if composer == "cc_permuted_gauge_null":
            return np.vstack([transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_perm"], bank_ww["R_perm"], alpha_gauge=alpha_sent, pool="mean") for ids in ids_list])
        if composer == "cc_abelian_gauge":
            return np.vstack([transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_ab"], bank_ww["R_ab"], alpha_gauge=alpha_sent, pool="mean") for ids in ids_list])
        if composer == "cc_procrustes_gauge":
            return np.vstack([transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], alpha_gauge=alpha_sent, pool="mean") for ids in ids_list])
        if composer == "cc_ridge_linear_raw":
            return np.vstack([transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_ridge"], bank_ww["R_ridge"], alpha_gauge=alpha_sent, pool="mean", normalize_rot=False) for ids in ids_list])
        if composer == "cc_ridge_linear_unit_rot":
            return np.vstack([transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_ridge"], bank_ww["R_ridge"], alpha_gauge=alpha_sent, pool="mean", normalize_rot=True) for ids in ids_list])
        raise ValueError(composer)

    composers = [
        "cc_mean", "cc_ordered_uv_unif", "cc_identity_recurrent", "cc_permuted_gauge_null",
        "cc_abelian_gauge", "cc_procrustes_gauge", "cc_ridge_linear_raw", "cc_ridge_linear_unit_rot",
    ]

    p3_arms: Dict[str, Any] = {}
    p3_vecs: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
        m: {t: {} for t in ("gpt2_L6", "gpt2_L12", "qwen_L14")} for m in ("top1", "top10", "mrr")
    }
    p3_ord_vecs: Dict[str, Dict[str, np.ndarray]] = {
        "g12_raw": {}, "q14_raw": {}, "g12_shift_rem": {}, "q14_shift_rem": {}
    }
    p4_composers: Dict[str, Any] = {}

    def _center_unit(X: np.ndarray, mu: np.ndarray) -> np.ndarray:
        return row_l2_normalize(X - mu[None, :])

    p4_llm_refs: Dict[str, Any] = {}
    for lname, hdict, li in [("gpt2_L12", gpt2_h, 12), ("qwen_L14", qwen_h, 14)]:
        mu_l = np.mean(hdict["val"][li], axis=0)
        ra, rb = _center_unit(hdict["role_a"][li], mu_l), _center_unit(hdict["role_b"][li], mu_l)
        np_v, nn_v = _center_unit(hdict["neg_pos"][li], mu_l), _center_unit(hdict["neg_neg"][li], mu_l)
        pp_v, pn_v, pa_v = _center_unit(hdict["pol_pos"][li], mu_l), _center_unit(hdict["pol_neg"][li], mu_l), _center_unit(hdict["pol_ant"][li], mu_l)
        role_sep = 1.0 - np.sum(ra * rb, axis=1)
        neg_sep = 1.0 - np.sum(np_v * nn_v, axis=1)
        pol_delta = np.sum(pn_v * pa_v, axis=1) - np.sum(pp_v * pa_v, axis=1)
        p4_llm_refs[lname] = {
            "role_swap_100_centered_sep": round(float(np.mean(role_sep)), 6),
            "role_swap_src_orc_25_centered_sep": round(float(np.mean(role_sep[75:100])), 6),
            "direct_neg_30_centered_sep": round(float(np.mean(neg_sep)), 6),
            "polarity_inversion_30_delta_toward_antonym": round(float(np.mean(pol_delta)), 6),
            "polarity_inversion_30_frac_positive": round(float(np.mean(pol_delta > 0.0)), 6),
        }

    for comp in composers:
        E_val = _embed_list(val_ids_list, comp)
        E_test = _embed_list(test_ids_list, comp)
        E_rev = _embed_list(test_rev_ids_list, comp)

        g6_s, g6_t1, g6_t10, g6_mrr, _ = eval_procrustes_retrieval(E_val, E_test, gpt2_h["val"][6], gpt2_h["test"][6])
        g12_s, g12_t1, g12_t10, g12_mrr, ch_g12 = eval_procrustes_retrieval(E_val, E_test, gpt2_h["val"][12], gpt2_h["test"][12])
        q14_s, q14_t1, q14_t10, q14_mrr, ch_q14 = eval_procrustes_retrieval(E_val, E_test, qwen_h["val"][14], qwen_h["test"][14])

        for tk, t1v, t10v, mrrv in [("gpt2_L6", g6_t1, g6_t10, g6_mrr), ("gpt2_L12", g12_t1, g12_t10, g12_mrr), ("qwen_L14", q14_t1, q14_t10, q14_mrr)]:
            p3_vecs["top1"][tk][comp] = t1v
            p3_vecs["top10"][tk][comp] = t10v
            p3_vecs["mrr"][tk][comp] = mrrv

        def _proj_centered_pair(chart: Any, H_val_tgt: np.ndarray, S_a: np.ndarray, S_b: np.ndarray, H_a: np.ndarray, H_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            mu_s = np.mean(row_l2_normalize(chart.transform_source(row_l2_normalize(E_val))), axis=0)
            mu_t = np.mean(row_l2_normalize(chart.project_target(H_val_tgt)), axis=0)
            pa = row_l2_normalize(row_l2_normalize(chart.transform_source(row_l2_normalize(S_a))) - mu_s)
            pb = row_l2_normalize(row_l2_normalize(chart.transform_source(row_l2_normalize(S_b))) - mu_s)
            ta = row_l2_normalize(row_l2_normalize(chart.project_target(H_a)) - mu_t)
            tb = row_l2_normalize(row_l2_normalize(chart.project_target(H_b)) - mu_t)
            return pa, pb, ta, tb

        # Pillar 3 forward vs reversed: BOTH val-centered AND LOO shift-removed 2x2!
        pa_g, pb_g, ta_g, tb_g = _proj_centered_pair(ch_g12, gpt2_h["val"][12], E_test, E_rev, gpt2_h["test"][12], gpt2_h["test_rev"][12])
        pa_q, pb_q, ta_q, tb_q = _proj_centered_pair(ch_q14, qwen_h["val"][14], E_test, E_rev, qwen_h["test"][14], qwen_h["test_rev"][14])
        o_g12_raw = eval_2x2_match(pa_g, pb_g, ta_g, tb_g)
        o_q14_raw = eval_2x2_match(pa_q, pb_q, ta_q, tb_q)
        o_g12_sr = eval_2x2_shift_removed(pa_g, pb_g, ta_g, tb_g)
        o_q14_sr = eval_2x2_shift_removed(pa_q, pb_q, ta_q, tb_q)
        p3_ord_vecs["g12_raw"][comp] = o_g12_raw
        p3_ord_vecs["q14_raw"][comp] = o_q14_raw
        p3_ord_vecs["g12_shift_rem"][comp] = o_g12_sr
        p3_ord_vecs["q14_shift_rem"][comp] = o_q14_sr

        p3_arms[comp] = {
            "gpt2_L6": g6_s, "gpt2_L12": g12_s, "qwen_L14": q14_s,
            "order_rev_2x2_gpt2_L12": round(float(np.mean(o_g12_raw)), 6),
            "order_rev_2x2_qwen_L14": round(float(np.mean(o_q14_raw)), 6),
            "order_rev_shift_removed_2x2_gpt2_L12": round(float(np.mean(o_g12_sr)), 6),
            "order_rev_shift_removed_2x2_qwen_L14": round(float(np.mean(o_q14_sr)), 6),
            "raw_fwd_vs_rev_sep": round(float(np.mean(1.0 - np.sum(row_l2_normalize(E_test) * row_l2_normalize(E_rev), axis=1))), 6),
        }
        print(
            f"  [P3 {comp:<24}] G6 T1={g6_s['top1']*100:5.2f}% | G12 T1={g12_s['top1']*100:5.2f}% T10={g12_s['top10']*100:5.2f}% | "
            f"Q14 T1={q14_s['top1']*100:5.2f}% | Ord(raw/sr) G12={np.mean(o_g12_raw)*100:4.1f}/{np.mean(o_g12_sr)*100:4.1f}% Q14={np.mean(o_q14_raw)*100:4.1f}/{np.mean(o_q14_sr)*100:4.1f}%",
            flush=True,
        )

        # Pillar 4: Counterbalanced Role-Swap 100 + Neg 30 + Polarity 30 (BOTH raw & shift-removed 2x2!)
        mu_e = np.mean(E_val, axis=0)
        E_ra, E_rb = _embed_list(role_a_ids, comp), _embed_list(role_b_ids, comp)
        E_np, E_nn = _embed_list(neg_pos_ids, comp), _embed_list(neg_neg_ids, comp)
        E_pp, E_pn, E_pa = _embed_list(pol_pos_ids, comp), _embed_list(pol_neg_ids, comp), _embed_list(pol_ant_ids, comp)

        c_ra, c_rb = _center_unit(E_ra, mu_e), _center_unit(E_rb, mu_e)
        c_np, c_nn = _center_unit(E_np, mu_e), _center_unit(E_nn, mu_e)
        c_pp, c_pn, c_pa = _center_unit(E_pp, mu_e), _center_unit(E_pn, mu_e), _center_unit(E_pa, mu_e)

        role_sep = 1.0 - np.sum(c_ra * c_rb, axis=1)
        neg_sep = 1.0 - np.sum(c_np * c_nn, axis=1)
        pol_delta = np.sum(c_pn * c_pa, axis=1) - np.sum(c_pp * c_pa, axis=1)

        rg_pa, rg_pb, rg_ta, rg_tb = _proj_centered_pair(ch_g12, gpt2_h["val"][12], E_ra, E_rb, gpt2_h["role_a"][12], gpt2_h["role_b"][12])
        rq_pa, rq_pb, rq_ta, rq_tb = _proj_centered_pair(ch_q14, qwen_h["val"][14], E_ra, E_rb, qwen_h["role_a"][14], qwen_h["role_b"][14])
        r_g12_raw = eval_2x2_match(rg_pa, rg_pb, rg_ta, rg_tb)
        r_q14_raw = eval_2x2_match(rq_pa, rq_pb, rq_ta, rq_tb)
        # Orientation-correct LOO shift removal computed strictly within each 25-pair canonical stratum (closes R2-P2-1!)
        r_g12_sr = np.empty(len(role_pairs), dtype=np.float64)
        r_q14_sr = np.empty(len(role_pairs), dtype=np.float64)
        for s_idx in range(4):
            lo_i, hi_i = s_idx * 25, (s_idx + 1) * 25
            r_g12_sr[lo_i:hi_i] = eval_2x2_shift_removed(
                rg_pa[lo_i:hi_i], rg_pb[lo_i:hi_i], rg_ta[lo_i:hi_i], rg_tb[lo_i:hi_i]
            )
            r_q14_sr[lo_i:hi_i] = eval_2x2_shift_removed(
                rq_pa[lo_i:hi_i], rq_pb[lo_i:hi_i], rq_ta[lo_i:hi_i], rq_tb[lo_i:hi_i]
            )

        ng_pa, ng_pb, ng_ta, ng_tb = _proj_centered_pair(ch_g12, gpt2_h["val"][12], E_np, E_nn, gpt2_h["neg_pos"][12], gpt2_h["neg_neg"][12])
        nq_pa, nq_pb, nq_ta, nq_tb = _proj_centered_pair(ch_q14, qwen_h["val"][14], E_np, E_nn, qwen_h["neg_pos"][14], qwen_h["neg_neg"][14])
        n_g12_raw, n_g12_sr = eval_2x2_match(ng_pa, ng_pb, ng_ta, ng_tb), eval_2x2_shift_removed(ng_pa, ng_pb, ng_ta, ng_tb)
        n_q14_raw, n_q14_sr = eval_2x2_match(nq_pa, nq_pb, nq_ta, nq_tb), eval_2x2_shift_removed(nq_pa, nq_pb, nq_ta, nq_tb)

        strata_res = {}
        for s_idx, s_name in enumerate(["transitive_animate", "institutional_agency", "spatial_causal", "src_orc_exact_bow"]):
            lo_i, hi_i = s_idx * 25, (s_idx + 1) * 25
            strata_res[s_name] = {
                "centered_sep": round(float(np.mean(role_sep[lo_i:hi_i])), 6),
                "llm_2x2_gpt2_L12": round(float(np.mean(r_g12_raw[lo_i:hi_i])), 6),
                "llm_2x2_qwen_L14": round(float(np.mean(r_q14_raw[lo_i:hi_i])), 6),
                "shift_removed_2x2_gpt2_L12": round(float(np.mean(r_g12_sr[lo_i:hi_i])), 6),
                "shift_removed_2x2_qwen_L14": round(float(np.mean(r_q14_sr[lo_i:hi_i])), 6),
            }

        p4_composers[comp] = {
            "role_swap_100": {
                "centered_sep_mean": round(float(np.mean(role_sep)), 6),
                "centered_sep_std": round(float(np.std(role_sep, ddof=1)), 6),
                "llm_2x2_gpt2_L12": round(float(np.mean(r_g12_raw)), 6),
                "llm_2x2_qwen_L14": round(float(np.mean(r_q14_raw)), 6),
                "shift_removed_2x2_gpt2_L12": round(float(np.mean(r_g12_sr)), 6),
                "shift_removed_2x2_qwen_L14": round(float(np.mean(r_q14_sr)), 6),
                "by_stratum": strata_res,
            },
            "direct_negation_30": {
                "centered_sep_mean": round(float(np.mean(neg_sep)), 6),
                "llm_2x2_gpt2_L12": round(float(np.mean(n_g12_raw)), 6),
                "llm_2x2_qwen_L14": round(float(np.mean(n_q14_raw)), 6),
                "shift_removed_2x2_gpt2_L12": round(float(np.mean(n_g12_sr)), 6),
                "shift_removed_2x2_qwen_L14": round(float(np.mean(n_q14_sr)), 6),
            },
            "polarity_inversion_30": {
                "delta_cos_toward_antonym": round(float(np.mean(pol_delta)), 6),
                "frac_closer_to_antonym": round(float(np.mean(pol_delta > 0.0)), 6),
            },
            "_vecs": {
                "r_g12_raw": r_g12_raw, "r_q14_raw": r_q14_raw,
                "r_g12_sr": r_g12_sr, "r_q14_sr": r_q14_sr,
            },
        }
        print(
            f"  [P4 {comp:<24}] Role100 sep={np.mean(role_sep):.4f} G12(raw/sr)={np.mean(r_g12_raw)*100:4.1f}/{np.mean(r_g12_sr)*100:4.1f}% "
            f"Q14(raw/sr)={np.mean(r_q14_raw)*100:4.1f}/{np.mean(r_q14_sr)*100:4.1f}% | PolDelta={np.mean(pol_delta):+.4f}",
            flush=True,
        )

    # Pillar 3 10,000-draw article-clustered bootstrap contrasts across Top-1, Top-10, MRR, AND Order 2x2 (closes R2-P2-6!)
    N_BOOT = 10_000
    p3_pairs = [
        ("procrustes_vs_cc_mean", "cc_procrustes_gauge", "cc_mean"),
        ("procrustes_vs_ordered_uv", "cc_procrustes_gauge", "cc_ordered_uv_unif"),
        ("procrustes_vs_identity_rec", "cc_procrustes_gauge", "cc_identity_recurrent"),
        ("procrustes_vs_permuted_null", "cc_procrustes_gauge", "cc_permuted_gauge_null"),
        ("procrustes_vs_abelian", "cc_procrustes_gauge", "cc_abelian_gauge"),
        ("procrustes_vs_ridge_raw", "cc_procrustes_gauge", "cc_ridge_linear_raw"),
        ("procrustes_vs_ridge_unit_rot", "cc_procrustes_gauge", "cc_ridge_linear_unit_rot"),
    ]
    p3_retrieval_contrasts: Dict[str, Any] = {}
    for met in ("top1", "top10", "mrr"):
        p3_retrieval_contrasts[met] = {}
        for tk in ("gpt2_L6", "gpt2_L12", "qwen_L14"):
            raw_ps, tmp = [], []
            for cid, a_c, b_c in p3_pairs:
                st = cluster_paired_bootstrap_ci(p3_vecs[met][tk][a_c], p3_vecs[met][tk][b_c], test_art_ids, n_boot=N_BOOT, seed=42)
                raw_ps.append(st["p_2s"])
                tmp.append((cid, st))
            p3_retrieval_contrasts[met][tk] = {}
            for (cid, st), ph in zip(tmp, holm_adjust(raw_ps)):
                st["p_holm7"] = round(float(ph), 6)
                p3_retrieval_contrasts[met][tk][cid] = st

    p3_order_contrasts: Dict[str, Any] = {}
    for ok in ("g12_raw", "q14_raw", "g12_shift_rem", "q14_shift_rem"):
        raw_ps, tmp = [], []
        for cid, a_c, b_c in p3_pairs:
            st = cluster_paired_bootstrap_ci(p3_ord_vecs[ok][a_c], p3_ord_vecs[ok][b_c], test_art_ids, n_boot=N_BOOT, seed=42)
            raw_ps.append(st["p_2s"])
            tmp.append((cid, st))
        p3_order_contrasts[ok] = {}
        for (cid, st), ph in zip(tmp, holm_adjust(raw_ps)):
            st["p_holm7"] = round(float(ph), 6)
            p3_order_contrasts[ok][cid] = st

    # Pillar 4 10,000-draw paired bootstrap contrasts (both raw AND canonical per-stratum LOO shift-removed!)
    p4_contrasts: Dict[str, Any] = {}
    p4_pairs = [
        ("role100_g12_raw_proc_vs_mean", "cc_procrustes_gauge", "cc_mean", "r_g12_raw"),
        ("role100_g12_raw_proc_vs_identity", "cc_procrustes_gauge", "cc_identity_recurrent", "r_g12_raw"),
        ("role100_g12_raw_proc_vs_abelian", "cc_procrustes_gauge", "cc_abelian_gauge", "r_g12_raw"),
        ("role100_g12_raw_proc_vs_ridge_raw", "cc_procrustes_gauge", "cc_ridge_linear_raw", "r_g12_raw"),
        ("role100_g12_sr_proc_vs_mean", "cc_procrustes_gauge", "cc_mean", "r_g12_sr"),
        ("role100_g12_sr_proc_vs_identity", "cc_procrustes_gauge", "cc_identity_recurrent", "r_g12_sr"),
        ("role100_g12_sr_proc_vs_abelian", "cc_procrustes_gauge", "cc_abelian_gauge", "r_g12_sr"),
        ("role100_g12_sr_proc_vs_ridge_raw", "cc_procrustes_gauge", "cc_ridge_linear_raw", "r_g12_sr"),
        ("role100_q14_sr_proc_vs_mean", "cc_procrustes_gauge", "cc_mean", "r_q14_sr"),
        ("role100_q14_sr_proc_vs_identity", "cc_procrustes_gauge", "cc_identity_recurrent", "r_q14_sr"),
    ]
    p4_raw_ps, p4_tmp = [], []
    for cid, a_c, b_c, key in p4_pairs:
        st = paired_bootstrap_ci(p4_composers[a_c]["_vecs"][key], p4_composers[b_c]["_vecs"][key], n_boot=N_BOOT, seed=42)
        p4_raw_ps.append(st["p_2s"])
        p4_tmp.append((cid, st))
    for (cid, st), ph in zip(p4_tmp, holm_adjust(p4_raw_ps)):
        st["p_holm10"] = round(float(ph), 6)
        p4_contrasts[cid] = st

    for comp in composers:
        del p4_composers[comp]["_vecs"]

    run_finished_utc = datetime.now(timezone.utc).isoformat()
    results = {
        "version": "organ4_procrustes_50k_2.1.0",
        "run_started_utc": run_started_utc,
        "run_finished_utc": run_finished_utc,
        "provenance": {
            "procrustes_gauge_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "procrustes_gauge.py"),
            "sparse_coherence_capital_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "sparse_coherence_capital.py"),
            "cache_builder_script_sha256": sha256_file(ROOT / "build_organ4_50k_caches.py"),
            "val_calibration_sha256": sha256_file(CAL_JSON),
            "pillar1_script_sha256": sha256_file(ROOT / "organ4_pillar1_r_super_npd.py"),
            "probes_script_sha256": sha256_file(ROOT / "organ4_compositional_probes.py"),
            "bench_script_sha256": sha256_file(Path(__file__).resolve()),
            "atlas_cache_sha256": sha256_file(CACHE_DIR / "cc_dirjw_p05_80st_s911.npz"),
            "trigram_uw_cache_sha256": sha256_file(CACHE_DIR / "wt103_trigram_stats_k2000_uw.npz"),
            "trigram_uu_cache_sha256": sha256_file(CACHE_DIR / "wt103_trigram_stats_k2000_uu.npz"),
            "trigram_ww_cache_sha256": sha256_file(CACHE_DIR / "wt103_trigram_stats_k2000_ww.npz"),
        },
        "locked_hyperparameters_val_only": hp,
        "operator_bank_invariants": {
            "UW": bank_uw["invariants"],
            "UU": bank_uu["invariants"],
            "WW": bank_ww["invariants"],
        },
        "pillar1_r_super_npd_folding": p1_res,
        "pillar2_wikitext103_50k_lm": p2_res,
        "pillar3_sentence_alignment_33articles": {
            "val_meta": val_s_meta,
            "post1202_test_meta": test_s_meta,
            "alpha_sent_unsupervised": alpha_sent,
            "n_boot_clustered": N_BOOT,
            "llm_norm_diagnostics": {"gpt2": gpt2_nd, "qwen": qwen_nd},
            "arms": p3_arms,
            "paired_contrasts_retrieval_clustered": p3_retrieval_contrasts,
            "paired_contrasts_order_clustered": p3_order_contrasts,
        },
        "pillar4_compositional_probes": {
            "n_role_swap_pairs": len(role_pairs),
            "shift_removal_mode": "canonical_orientation_per_25pair_stratum",
            "n_direct_negation_pairs": len(neg_pairs),
            "n_polarity_inversion_triplets": len(pol_triplets),
            "n_boot_paired": N_BOOT,
            "overlap_normalization": "lowercase_alphanumeric_space",
            "wikitext103_overlap_val_hits": probe_val_hits,
            "wikitext103_overlap_test_hits": probe_test_hits,
            "llm_references": p4_llm_refs,
            "composers": p4_composers,
            "paired_contrasts": p4_contrasts,
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"[{run_finished_utc}] === ALL 4 PILLARS v2.1.0 COMPLETE in {results['total_elapsed_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Track A Step 2: Confirmatory Evaluation of the Full 50,257-Token WikiText-103
Fiber-Bundle Pure-Physics Hybrid Language Model (`zero_nn v0.5.0`).

Implements all arms, exact 50,257-way canonical Boltzmann-Gibbs normalization (tau = 1.0
strictly fixed for all primary hybrid arms), 12 pre-registered exact 2^20 DP Wilcoxon +
Holm-12 contrasts across all 60 real Wikipedia articles partitioned into 20 strictly
article-disjoint chunks (0 split articles, 277,498 transitions), full-277k and 20-context
float64 normalization audits, 3-arm MPS-vs-CPU64 parity checks, and strict 0.0 causality check.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
_PLATONIC_CANDIDATES = [
    ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds",
    ROOT.parents[3] / "coherence-lattice" / "platonic-manifolds",
]
PLATONIC_ROOT = next(p for p in _PLATONIC_CANDIDATES if (p / "zero_nn").exists())
TOK_PATH = ROOT.parent.parent / "coherence-lattice-compression" / "results" / "gate20a_v2_dryrun_svd" / "wikitext103_gpt2_tokens.pt"
CACHE_DIR = ROOT / "cache"
PREV_CAL_JSON = ROOT / "val_calibration_organ4_procrustes_50k.json"
CAL_JSON = ROOT / "val_calibration_fiber_bundle_50k.json"
PREREG_MD = ROOT / "PREREGISTRATION_FIBER_BUNDLE_50K_LM.md"
OUT_JSON = ROOT / "results_fiber_bundle_50k_lm.json"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
GPT2_SNAP = HF_HUB / "models--gpt2" / "snapshots" / "607a30d783dfa663caf39e06633721c8d4cfcd7e"

if str(PLATONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATONIC_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zero_nn import (
    build_centered_semantic_atlas,
    build_exact_mkn_prob_batch,
    fit_abelian_torus_u1,
    fit_mkn3_eval_tables,
    fit_mkn4_eval_tables,
    fit_procrustes_orthogonal,
    fit_ridge_linear_operator,
    holm_adjust,
    real_schur_torus_basis,
    relax_spherical_nematic_batch_diagnostics,
    rollout_causal_semantic_base,
    score_gibbs_fiber_bundle_cpu64,
)
from organ4_pillar1_r_super_npd import exact_wilcoxon_signed_rank_two_sided

EOS_ID = 50256
V = 50257


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_wiki_article_title(txt: str) -> bool:
    if not re.match(r"^=\s+[^=].*[^=]\s+=$", txt):
        return False
    inner = txt[1:-1].strip()
    if re.match(r"^\d+(\.\d+)?\s+[a-z]", inner):
        return False
    return True


def group_articles_with_meta(toks: np.ndarray, tokenizer: Any) -> List[Dict[str, Any]]:
    eos_pos = np.flatnonzero(toks == EOS_ID)
    blocks: List[np.ndarray] = []
    s = 0
    for ep in eos_pos.tolist():
        blocks.append(toks[s:ep])
        s = ep + 1
    if s < len(toks):
        blocks.append(toks[s:])

    articles: List[Dict[str, Any]] = []
    cur_blocks: List[Tuple[int, np.ndarray]] = []
    cur_title = ""
    for bi, blk in enumerate(blocks):
        txt = tokenizer.decode(blk.tolist()).strip()
        if is_wiki_article_title(txt):
            if cur_blocks:
                articles.append({
                    "title": cur_title,
                    "min_block": cur_blocks[0][0],
                    "blocks": [b for _, b in cur_blocks],
                    "n_tokens": sum(len(b) for _, b in cur_blocks),
                })
            cur_title = txt
            cur_blocks = [(bi, blk)]
        else:
            if not cur_blocks:
                cur_title = f"preamble_{bi}"
            cur_blocks.append((bi, blk))
    if cur_blocks:
        articles.append({
            "title": cur_title,
            "min_block": cur_blocks[0][0],
            "blocks": [b for _, b in cur_blocks],
            "n_tokens": sum(len(b) for _, b in cur_blocks),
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


def solve_uw_banks(npz_path: Path, prev_hp: Dict[str, Any]) -> Dict[str, Any]:
    dat = np.load(npz_path)
    tok_to_slot = dat["tok_to_slot"]
    counts = dat["counts"]
    M_glob, G_glob = dat["M_glob"], dat["G_glob"]
    M_slots, G_slots = dat["M_slots"], dat["G_slots"]
    K, d, _ = M_slots.shape
    lam_p = float(prev_hp["reg_lam_proc"])
    cs_cfg = prev_hp["ridge_count_scaled_opt"]
    eye_p = lam_p * np.eye(d, dtype=np.float64)

    R_proc = np.empty((K + 1, d, d), dtype=np.float64)
    R_ab = np.empty((K + 1, d, d), dtype=np.float64)
    R_rcs = np.empty((K + 1, d, d), dtype=np.float64)

    R_fb = fit_procrustes_orthogonal(M_glob + eye_p)
    Q_ab = real_schur_torus_basis(R_fb)
    R_proc[:] = R_fb
    R_ab[:] = fit_abelian_torus_u1(M_glob + eye_p, Q_basis=Q_ab)
    R_rcs[:] = fit_ridge_linear_operator(
        G_glob, M_glob,
        reg_lam=float(cs_cfg["lam_rel"]) * (float(counts[K]) / float(d)),
        shrink_to_identity=bool(cs_cfg["shrink_to_identity"]),
    )

    fitted: List[int] = []
    for s in range(K):
        if int(counts[s]) < 50:
            continue
        R_proc[s] = fit_procrustes_orthogonal(M_slots[s] + eye_p)
        R_ab[s] = fit_abelian_torus_u1(M_slots[s] + eye_p, Q_basis=Q_ab)
        R_rcs[s] = fit_ridge_linear_operator(
            G_slots[s], M_slots[s],
            reg_lam=float(cs_cfg["lam_rel"]) * (float(counts[s]) / float(d)),
            shrink_to_identity=bool(cs_cfg["shrink_to_identity"]),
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
        "R_proc": R_proc.astype(np.float32),
        "R_ab": R_ab.astype(np.float32),
        "R_rcs": R_rcs.astype(np.float32),
        "R_perm": R_perm.astype(np.float32),
    }


def make_fiber_vec(
    U_out: np.ndarray, p1: np.ndarray, cur: np.ndarray, t2s: np.ndarray, R: np.ndarray | None, alpha: float
) -> np.ndarray:
    N = len(cur)
    d = U_out.shape[1]
    out = np.empty((N, d), dtype=np.float32)
    a = np.float32(alpha)
    oma = np.float32(1.0 - alpha)
    bs = 8192
    for s0 in range(0, N, bs):
        s1 = min(N, s0 + bs)
        uc = U_out[cur[s0:s1]]
        up = U_out[p1[s0:s1]]
        rot = up if R is None else np.einsum("ni,nij->nj", up, R[t2s[cur[s0:s1]]])
        q = oma * uc + a * rot if alpha < 1.0 else rot
        qn = np.linalg.norm(q, axis=1, keepdims=True)
        out[s0:s1] = np.where(qn > 1e-12, q / np.maximum(qn, 1e-12), uc)
    return out


def eval_single_discount_kn_references(
    train_all: np.ndarray, test_prev: np.ndarray, test_cur: np.ndarray, test_tgt: np.ndarray, discount: float = 0.75
) -> Dict[str, Any]:
    """Exact CONV-013 single-discount KN-2 (D=0.75) and KN-3 (D=0.75) reference models."""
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
    p_cont = (cont_in + 1e-3) / float(np.sum(cont_in + 1e-3))

    def _lookup(keys_s: np.ndarray, vals: np.ndarray, q: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(keys_s, q)
        idx_c = np.minimum(idx, len(keys_s) - 1)
        return np.where(keys_s[idx_c] == q, vals[idx_c], 0)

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

    q_ctx = (test_prev.astype(np.uint64) << np.uint64(16)) | test_cur.astype(np.uint64)
    uniq_ctx = np.unique(q_ctx)
    p_tr = train_all[:-2].astype(np.uint64)
    m_tr = train_all[1:-1].astype(np.uint64)
    n_tr = train_all[2:].astype(np.uint64)
    v_tr = (p_tr != EOS_ID) & (m_tr != EOS_ID) & (n_tr != EOS_ID)
    p_tr, m_tr, n_tr = p_tr[v_tr], m_tr[v_tr], n_tr[v_tr]
    del v_tr

    kept = []
    for s0 in range(0, len(p_tr), 5_000_000):
        s1 = min(len(p_tr), s0 + 5_000_000)
        ctx_c = (p_tr[s0:s1] << np.uint64(16)) | m_tr[s0:s1]
        pos = np.searchsorted(uniq_ctx, ctx_c)
        pos_c = np.minimum(pos, len(uniq_ctx) - 1)
        hit = uniq_ctx[pos_c] == ctx_c
        if np.any(hit):
            kept.append((ctx_c[hit] << np.uint64(16)) | n_tr[s0:s1][hit])
    del p_tr, m_tr, n_tr
    all_k = np.concatenate(kept) if kept else np.empty(0, dtype=np.uint64)
    u_tri, c_tri = np.unique(all_k, return_counts=True)
    del all_k, kept

    tri_ctx = u_tri >> np.uint64(16)
    ctx_i = np.searchsorted(uniq_ctx, tri_ctx)
    tri_tot = np.bincount(ctx_i, weights=c_tri.astype(np.float64), minlength=len(uniq_ctx))
    tri_types = np.bincount(ctx_i, minlength=len(uniq_ctx)).astype(np.float64)
    q_tri = (q_ctx << np.uint64(16)) | test_tgt.astype(np.uint64)
    c_012 = _lookup(u_tri, c_tri, q_tri).astype(np.float64) if len(u_tri) > 0 else np.zeros(len(q_tri))
    q_ci = np.searchsorted(uniq_ctx, q_ctx)
    p_tri = np.where(
        tri_tot[q_ci] > 0.0,
        np.maximum(c_012 - discount, 0.0) / np.maximum(tri_tot[q_ci], 1.0)
        + (discount * tri_types[q_ci] / np.maximum(tri_tot[q_ci], 1.0)) * p_kn2,
        p_kn2,
    )
    nll_tri = -np.log(np.maximum(p_tri, 1e-30))
    return {"nll_kn2": nll_kn2, "nll_kn3_d075": nll_tri}


def summarize_arm(
    nll: np.ndarray,
    chunk_offsets: np.ndarray,
    in_k_mask: np.ndarray,
    top1: np.ndarray | None = None,
    top5: np.ndarray | None = None,
    mrr: np.ndarray | None = None,
    extra: Dict[str, Any] | None = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    c_nlls = np.array(
        [float(np.mean(nll[chunk_offsets[i] : chunk_offsets[i + 1]])) for i in range(20)], dtype=np.float64
    )
    nll_all = float(np.mean(nll))
    rec: Dict[str, Any] = {
        "nll_overall": round(nll_all, 6),
        "ppl_overall": round(math.exp(nll_all), 2),
        "chunk_nll_mean": round(float(np.mean(c_nlls)), 6),
        "chunk_nll_std": round(float(np.std(c_nlls, ddof=1)), 6),
        "nll_in_top2000_ops": round(float(np.mean(nll[in_k_mask])), 6),
        "ppl_in_top2000_ops": round(math.exp(float(np.mean(nll[in_k_mask]))), 2),
        "nll_tail_fallback": round(float(np.mean(nll[~in_k_mask])), 6),
        "ppl_tail_fallback": round(math.exp(float(np.mean(nll[~in_k_mask]))), 2),
        "per_chunk_nll": [round(float(x), 6) for x in c_nlls],
    }
    if top1 is not None and top5 is not None and mrr is not None:
        rec["top1"] = round(float(np.mean(top1)), 6)
        rec["top5"] = round(float(np.mean(top5)), 6)
        rec["mrr"] = round(float(np.mean(mrr)), 6)
    if extra:
        rec.update(extra)
    return rec, c_nlls


@torch.no_grad()
def _score_logits_stats(logits: torch.Tensor, tb: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ar = torch.arange(logits.shape[0], device=logits.device)
    lse = torch.logsumexp(logits, dim=1)
    t_log = logits[ar, tb]
    ranks = (logits > t_log.unsqueeze(1)).sum(dim=1)
    nll = (lse - t_log).cpu().numpy().astype(np.float64)
    rk = ranks.cpu().numpy().astype(np.float64)
    return nll, (rk == 0.0).astype(np.float64), (rk < 5.0).astype(np.float64), 1.0 / (rk + 1.0)


def main() -> None:
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    print(f"[{started_utc}] === Track A Confirmatory Benchmark: 50K Fiber-Bundle Hybrid LM (v1.0.0) ===", flush=True)

    prev_cal = json.loads(PREV_CAL_JSON.read_text())
    prev_hp = prev_cal["locked_hyperparameters"]
    cal = json.loads(CAL_JSON.read_text())
    assert cal["splits_used"] == ["train", "val"]
    hp = cal["locked_hyperparameters"]
    D4_locked = tuple(float(x) for x in cal["train_exact_mkn_discounts"]["D4"])
    print(
        f"Loaded val-locked hyperparameters: decay_lambda={hp['decay_lambda']}, sif_a={hp['sif_a']}, "
        f"hybrid_fiber_mode={hp['hybrid_fiber_mode']}, MKN3_FB=(bb={hp['hybrid_mkn3_full_fb_beta_base']}, bf={hp['hybrid_mkn3_full_fb_beta_fib']}), "
        f"MKN4_FB=(bb={hp['hybrid_mkn4_full_fb_beta_base']}, bf={hp['hybrid_mkn4_full_fb_beta_fib']})",
        flush=True,
    )

    atlas = np.load(CACHE_DIR / "cc_dirjw_p05_80st_s911.npz")
    U_out = atlas["U_out"].astype(np.float32)
    W_in = atlas["W_in"].astype(np.float32)

    toks_dict = torch.load(TOK_PATH, map_location="cpu", weights_only=False)
    train_all = toks_dict["train"].numpy().astype(np.int32)
    test_all = toks_dict["test"].numpy().astype(np.int32)
    del toks_dict

    gpt2_tok = AutoTokenizer.from_pretrained(str(GPT2_SNAP), local_files_only=True)
    test_articles = group_articles_with_meta(test_all, gpt2_tok)
    assert len(test_articles) == 60, f"Expected 60 real Wikipedia test articles, got {len(test_articles)}"
    test_chunks = partition_articles_into_20_chunks(test_articles, n_chunks=20)
    assert sum(len(c) for c in test_chunks) == 60

    train_uni = np.bincount(train_all, minlength=V).astype(np.int64)
    uni_no_eos = train_uni.copy()
    uni_no_eos[EOS_ID] = 0
    log_uni = np.log((uni_no_eos.astype(np.float64) + 1.0) / float(uni_no_eos.sum() + V)).astype(np.float32)

    sif_a = float("inf") if hp["sif_a"] is None else float(hp["sif_a"])
    dec_lam = float(hp["decay_lambda"])
    U_sem_c, sif_w, _ = build_centered_semantic_atlas(U_out, train_uni, eos_id=EOS_ID, sif_a=sif_a, center=True)
    U_sem_u, _, _ = build_centered_semantic_atlas(U_out, train_uni, eos_id=EOS_ID, sif_a=sif_a, center=False)
    rng_null = np.random.default_rng(2026)
    U_rand = rng_null.standard_normal(U_out.shape).astype(np.float32)
    U_rand /= np.maximum(np.linalg.norm(U_rand, axis=1, keepdims=True), 1e-12)
    U_rand[EOS_ID] = 0.0

    # Programmatic strict causality audit on test article 0 (0.0e+00 future leakage!)
    a0_blks = [b.copy() for b in test_chunks[0][0]["blocks"]]
    _, _, _, _, b_orig = rollout_causal_semantic_base([a0_blks], U_sem_c, sif_w, decay_lambda=dec_lam)
    a0_mut = [b.copy() for b in a0_blks]
    # Find first block with len >= 10 and mutate its last 3 tokens
    mut_row_end = 0
    for b_i, blk in enumerate(a0_mut):
        if len(blk) >= 10:
            blk[-3:] = (blk[-3:] + 17) % (V - 1)
            mut_row_end += len(blk) - 5
            break
        elif len(blk) >= 4:
            mut_row_end += len(blk) - 2
    _, _, _, _, b_mut = rollout_causal_semantic_base([a0_mut], U_sem_c, sif_w, decay_lambda=dec_lam)
    causality_max_leak = float(np.max(np.abs(b_orig[:mut_row_end] - b_mut[:mut_row_end])))
    assert causality_max_leak == 0.0, f"Causality leak detected: {causality_max_leak}"
    print(f"Strict causality audit on test article 0 (first {mut_row_end} steps): max_future_leak = {causality_max_leak:.1e}", flush=True)

    # Rollout all 20 article-disjoint chunks (article-boundary reset strictly enforced!)
    p2_l, p1_l, cur_l, tgt_l = [], [], [], []
    b_c_l, b_u_l, b_r_l = [], [], []
    chunk_lens: List[int] = []
    chunk_art_counts = [len(c) for c in test_chunks]
    for ch in test_chunks:
        ch_arts = [a["blocks"] for a in ch]
        p2c, p1c, curc, tgtc, bc = rollout_causal_semantic_base(ch_arts, U_sem_c, sif_w, decay_lambda=dec_lam)
        _, _, _, _, bu = rollout_causal_semantic_base(ch_arts, U_sem_u, sif_w, decay_lambda=dec_lam)
        _, _, _, _, br = rollout_causal_semantic_base(ch_arts, U_rand, sif_w, decay_lambda=dec_lam)
        p2_l.append(p2c); p1_l.append(p1c); cur_l.append(curc); tgt_l.append(tgtc)
        b_c_l.append(bc); b_u_l.append(bu); b_r_l.append(br)
        chunk_lens.append(int(len(tgtc)))

    all_p2 = np.concatenate(p2_l); all_p1 = np.concatenate(p1_l)
    all_cur = np.concatenate(cur_l); all_tgt = np.concatenate(tgt_l)
    B_sem = np.concatenate(b_c_l); B_unc = np.concatenate(b_u_l); B_rand = np.concatenate(b_r_l)
    chunk_offsets = np.cumsum([0] + chunk_lens)
    N = len(all_tgt)
    assert N == 277498, f"Expected exact 277,498 transitions matching CONV-013, got {N}"
    print(f"Exact 60 test articles -> 20 disjoint chunks (0 split) | N = {N:,} transitions", flush=True)

    bank_uw = solve_uw_banks(CACHE_DIR / "wt103_trigram_stats_k2000_uw.npz", prev_hp)
    t2s = bank_uw["tok_to_slot"]
    in_k_mask = t2s[all_cur] < 2000

    use_pure_rot = hp["hybrid_fiber_mode"] == "pure_rot_a100"
    a_proc_sa = float(prev_hp["alpha_lm_proc"])
    a_proc_h = 1.0 if use_pure_rot else float(prev_hp["per_arm_alpha"]["procrustes_O128_gauge"])
    a_ab_h = 1.0 if use_pure_rot else float(prev_hp["per_arm_alpha"]["abelian_torus_op"])
    a_rcs_h = 1.0 if use_pure_rot else float(prev_hp["per_arm_alpha"]["ridge_count_scaled_opt"])
    a_id_h = 1.0 if use_pure_rot else float(prev_hp["per_arm_alpha"]["identity_op_val_alpha"])
    a_perm_h = 1.0 if use_pure_rot else float(prev_hp["per_arm_alpha"]["permuted_op_null"])

    F_proc_sa = make_fiber_vec(U_out, all_p1, all_cur, t2s, bank_uw["R_proc"], alpha=a_proc_sa)
    F_proc_h = make_fiber_vec(U_out, all_p1, all_cur, t2s, bank_uw["R_proc"], alpha=a_proc_h)
    F_ab_h = make_fiber_vec(U_out, all_p1, all_cur, t2s, bank_uw["R_ab"], alpha=a_ab_h)
    F_rcs_h = make_fiber_vec(U_out, all_p1, all_cur, t2s, bank_uw["R_rcs"], alpha=a_rcs_h)
    F_id_h = make_fiber_vec(U_out, all_p1, all_cur, t2s, None, alpha=a_id_h)
    F_perm_h = make_fiber_vec(U_out, all_p1, all_cur, t2s, bank_uw["R_perm"], alpha=a_perm_h)
    F_stat = U_out[all_cur]

    # Build exact train-only MKN-3, MKN-4, and CONV-013 single-discount KN-2/KN-3 references
    print("\n--- Building Exact Train-Only MKN-3, MKN-4, and Single-Discount KN-2/KN-3 Tables ---", flush=True)
    mkn3 = fit_mkn3_eval_tables(train_all, all_p1, all_cur, vocab_size=V, eos_id=EOS_ID)
    mkn4 = fit_mkn4_eval_tables(train_all, all_p2, all_p1, all_cur, vocab_size=V, eos_id=EOS_ID, discounts_4=D4_locked)
    assert np.allclose(mkn3.discounts_3, cal["train_exact_mkn_discounts"]["D3"], atol=1e-5)
    assert np.allclose(mkn3.discounts_2, cal["train_exact_mkn_discounts"]["D2"], atol=1e-5)
    kn_refs = eval_single_discount_kn_references(train_all, all_p1, all_cur, all_tgt, discount=0.75)
    del train_all

    # 20-context exact float64 probability-sum audit across frequent, median, rare contexts!
    sample_idx = np.linspace(0, N - 1, 20, dtype=int)
    P3_20, g3_20 = build_exact_mkn_prob_batch(mkn3, all_cur[sample_idx], mkn3.ctx2_idx[sample_idx], dtype=np.float64)
    P4_20, g4_20 = build_exact_mkn_prob_batch(
        mkn3, all_cur[sample_idx], mkn3.ctx2_idx[sample_idx], mkn4=mkn4, ctx3_batch=mkn4.ctx3_idx[sample_idx], dtype=np.float64
    )
    mkn3_20ctx_f64_err = float(np.max(np.abs(np.sum(P3_20, axis=1) - 1.0)))
    mkn4_20ctx_f64_err = float(np.max(np.abs(np.sum(P4_20, axis=1) - 1.0)))
    print(f"20-context exact float64 sum err: MKN-3={mkn3_20ctx_f64_err:.3e}, MKN-4={mkn4_20ctx_f64_err:.3e}", flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    W_t = torch.from_numpy(W_in.T.copy()).to(device)
    lu_t = torch.from_numpy(log_uni.copy()).to(device)
    C_cov_w = (W_in.astype(np.float64).T @ W_in.astype(np.float64)) / float(V)

    arms_res: Dict[str, Any] = {}
    chunk_nlls: Dict[str, np.ndarray] = {}

    # =========================================================================
    # TIER 1: Standalone Pure-Continuous Zero-NN LM (ZERO bigram/trigram counts)
    # =========================================================================
    print("\n--- Tier 1: Standalone Pure-Continuous Zero-NN LM (Zero Count Tables) ---", flush=True)
    # Compute relaxed standalone queries
    sa_bf = float(hp["sa_fiber_bundle_beta_fib"])
    sa_bb = float(hp["sa_fiber_bundle_beta_base"])
    Q_fb = sa_bf * F_proc_sa + sa_bb * B_sem
    Q_fb_n = np.linalg.norm(Q_fb, axis=1, keepdims=True)
    Q_fb_unit = np.where(Q_fb_n > 1e-12, Q_fb / np.maximum(Q_fb_n, 1e-12), F_proc_sa).astype(np.float32)
    rel_fb = relax_spherical_nematic_batch_diagnostics(
        Q_fb_unit, C_cov_w, gamma_nem=float(hp["sa_fb_relax_gamma_nem"]), steps=int(hp["sa_fb_relax_steps"]), eta_init=0.25
    )
    Z_fb_rel = rel_fb["Z"].astype(np.float32)

    rel_proc = relax_spherical_nematic_batch_diagnostics(
        F_proc_sa, C_cov_w, gamma_nem=float(prev_hp["gamma_nem"]), steps=int(prev_hp["relax_steps"]), eta_init=0.25
    )
    Z_proc_rel = rel_proc["Z"].astype(np.float32)

    t1_names = [
        "sa_static_cc", "sa_procrustes_fiber", "sa_procrustes_fiber_relax",
        "sa_sem_base_only", "sa_fiber_bundle_uncentered", "sa_fiber_bundle", "sa_fiber_bundle_plus_relax",
    ]
    t1_buf = {nm: {k: np.empty(N, dtype=np.float64) for k in ("nll", "top1", "top5", "mrr")} for nm in t1_names}
    b_stat_sa = float(prev_hp["per_arm_beta"]["static_cc_atlas"])
    b_proc_sa = float(prev_hp["per_arm_beta"]["procrustes_O128_gauge"])
    b_prel_sa = float(prev_hp["per_arm_beta"]["procrustes_O128_plus_relax"])
    b_base_sa = float(hp["sa_sem_base_only_beta"])
    b_unc_f, b_unc_b = float(hp["sa_fb_uncentered_beta_fib"]), float(hp["sa_fb_uncentered_beta_base"])
    b_fbrel = float(hp["sa_fb_relax_beta"])

    with torch.no_grad():
        for s0 in range(0, N, 1024):
            s1 = min(N, s0 + 1024)
            tb = torch.from_numpy(all_tgt[s0:s1].astype(np.int64)).to(device)
            lu_r = lu_t.unsqueeze(0)
            d_st = torch.from_numpy(F_stat[s0:s1]).to(device) @ W_t
            d_pr = torch.from_numpy(F_proc_sa[s0:s1]).to(device) @ W_t
            d_prr = torch.from_numpy(Z_proc_rel[s0:s1]).to(device) @ W_t
            d_bc = torch.from_numpy(B_sem[s0:s1]).to(device) @ W_t
            d_bu = torch.from_numpy(B_unc[s0:s1]).to(device) @ W_t
            d_fbr = torch.from_numpy(Z_fb_rel[s0:s1]).to(device) @ W_t
            cands = {
                "sa_static_cc": lu_r + b_stat_sa * d_st,
                "sa_procrustes_fiber": lu_r + b_proc_sa * d_pr,
                "sa_procrustes_fiber_relax": lu_r + b_prel_sa * d_prr,
                "sa_sem_base_only": lu_r + b_base_sa * d_bc,
                "sa_fiber_bundle_uncentered": lu_r + b_unc_f * d_pr + b_unc_b * d_bu,
                "sa_fiber_bundle": lu_r + sa_bf * d_pr + sa_bb * d_bc,
                "sa_fiber_bundle_plus_relax": lu_r + b_fbrel * d_fbr,
            }
            for nm, lg in cands.items():
                nv, t1v, t5v, mrv = _score_logits_stats(lg, tb)
                t1_buf[nm]["nll"][s0:s1] = nv
                t1_buf[nm]["top1"][s0:s1] = t1v
                t1_buf[nm]["top5"][s0:s1] = t5v
                t1_buf[nm]["mrr"][s0:s1] = mrv

    for nm in t1_names:
        ext = None
        if nm == "sa_fiber_bundle_plus_relax":
            ext = {
                "gamma_nem": float(hp["sa_fb_relax_gamma_nem"]),
                "beta_val_locked": b_fbrel,
                "relax_diagnostics": {
                    "frac_rows_moved": round(rel_fb["frac_rows_moved"], 6),
                    "mean_displacement": round(rel_fb["mean_displacement"], 6),
                    "steps_accepted": rel_fb["steps_accepted"],
                    "backtrack_rejections": rel_fb["backtrack_rejections"],
                    "mean_energy_init": round(rel_fb["mean_energy_init"], 6),
                    "mean_energy_final": round(rel_fb["mean_energy_final"], 6),
                    "mean_energy_drop": round(rel_fb["mean_energy_drop"], 8),
                    "mean_grad_norm_init": round(rel_fb["mean_grad_norm_init"], 6),
                    "mean_grad_norm_final": round(rel_fb["mean_grad_norm_final"], 6),
                },
            }
        rec, cn = summarize_arm(
            t1_buf[nm]["nll"], chunk_offsets, in_k_mask,
            t1_buf[nm]["top1"], t1_buf[nm]["top5"], t1_buf[nm]["mrr"], extra=ext
        )
        arms_res[nm] = rec
        chunk_nlls[nm] = cn
        print(f"  [T1 {nm:<28}] NLL={rec['nll_overall']:.4f} PPL={rec['ppl_overall']:7.2f} | T1={rec['top1']*100:5.2f}% MRR={rec['mrr']:.4f}", flush=True)

    # =========================================================================
    # TIER 2: Exact 50K MKN-3 & MKN-4 Symbolic + Hybrid Fiber-Bundle (tau=1.0!)
    # =========================================================================
    print("\n--- Tier 2: Exact Full-50K Symbolic & Pure-Physics Fiber-Bundle Hybrids (tau=1.0) ---", flush=True)
    for kn_nm, kn_vec in [("symbolic_kn_bigram", kn_refs["nll_kn2"]), ("symbolic_kn_trigram_d075", kn_refs["nll_kn3_d075"])]:
        rec, cn = summarize_arm(kn_vec, chunk_offsets, in_k_mask)
        arms_res[kn_nm] = rec
        chunk_nlls[kn_nm] = cn
        print(f"  [T2 {kn_nm:<34}] NLL={rec['nll_overall']:.4f} PPL={rec['ppl_overall']:7.2f}", flush=True)

    t2_names = [
        "symbolic_mkn_trigram",
        "symbolic_mkn3_tempered",
        "hybrid_mkn3_random_sphere_null",
        "hybrid_mkn3_static_cc_gated",
        "hybrid_mkn3_identity_gated",
        "hybrid_mkn3_permuted_fiber_gated",
        "hybrid_mkn3_abelian_fiber_gated",
        "hybrid_mkn3_ridge_fiber_gated",
        "hybrid_mkn3_procrustes_fiber_gated",
        "hybrid_mkn3_sem_base_only",
        "hybrid_mkn3_full_fiber_bundle",
        "hybrid_mkn3_full_fb_tempered",
        "symbolic_mkn_4gram",
        "hybrid_mkn4_full_fiber_bundle",
    ]
    t2_buf = {nm: {k: np.empty(N, dtype=np.float64) for k in ("nll", "top1", "top5", "mrr")} for nm in t2_names}

    b_rand = float(hp["hybrid_mkn3_random_sphere_beta"])
    b_base_only = float(hp["hybrid_mkn3_sem_base_only_beta"])
    fb_map = hp["hybrid_mkn3_gated_fiber_betas"]
    j3_bb, j3_bf = float(hp["hybrid_mkn3_full_fb_beta_base"]), float(hp["hybrid_mkn3_full_fb_beta_fib"])
    j4_bb, j4_bf = float(hp["hybrid_mkn4_full_fb_beta_base"]), float(hp["hybrid_mkn4_full_fb_beta_fib"])
    tau3_only = float(hp["diag_mkn3_tempered_tau"])
    tau3_fb = float(hp["diag_mkn3_fb_tempered_tau"])

    max_p3_sum_err_all = 0.0
    max_p4_sum_err_all = 0.0
    bs = 512
    with torch.no_grad():
        for s0 in range(0, N, bs):
            s1 = min(N, s0 + bs)
            P3_b, g3_b = build_exact_mkn_prob_batch(mkn3, all_cur[s0:s1], mkn3.ctx2_idx[s0:s1], dtype=np.float32)
            P4_b, g4_b = build_exact_mkn_prob_batch(
                mkn3, all_cur[s0:s1], mkn3.ctx2_idx[s0:s1], mkn4=mkn4, ctx3_batch=mkn4.ctx3_idx[s0:s1], dtype=np.float32
            )
            e3 = float(np.max(np.abs(P3_b.sum(axis=1) - 1.0)))
            e4 = float(np.max(np.abs(P4_b.sum(axis=1) - 1.0)))
            if e3 > max_p3_sum_err_all:
                max_p3_sum_err_all = e3
            if e4 > max_p4_sum_err_all:
                max_p4_sum_err_all = e4

            logP3 = torch.log(torch.from_numpy(P3_b).to(device).clamp_min(1e-38))
            logP4 = torch.log(torch.from_numpy(P4_b).to(device).clamp_min(1e-38))
            g3_t = torch.from_numpy(g3_b).to(device).unsqueeze(1)
            g4_t = torch.from_numpy(g4_b).to(device).unsqueeze(1)
            tb = torch.from_numpy(all_tgt[s0:s1].astype(np.int64)).to(device)

            d_base = torch.from_numpy(B_sem[s0:s1]).to(device) @ W_t
            d_rand = torch.from_numpy(B_rand[s0:s1]).to(device) @ W_t
            d_stat = torch.from_numpy(F_stat[s0:s1]).to(device) @ W_t
            d_id = torch.from_numpy(F_id_h[s0:s1]).to(device) @ W_t
            d_perm = torch.from_numpy(F_perm_h[s0:s1]).to(device) @ W_t
            d_ab = torch.from_numpy(F_ab_h[s0:s1]).to(device) @ W_t
            d_rcs = torch.from_numpy(F_rcs_h[s0:s1]).to(device) @ W_t
            d_proc = torch.from_numpy(F_proc_h[s0:s1]).to(device) @ W_t

            cands = {
                "symbolic_mkn_trigram": logP3,
                "symbolic_mkn3_tempered": tau3_only * logP3,
                "hybrid_mkn3_random_sphere_null": logP3 + b_rand * d_rand,
                "hybrid_mkn3_static_cc_gated": logP3 + (float(fb_map["static_cc"]) * g3_t) * d_stat,
                "hybrid_mkn3_identity_gated": logP3 + (float(fb_map["identity"]) * g3_t) * d_id,
                "hybrid_mkn3_permuted_fiber_gated": logP3 + (float(fb_map["permuted"]) * g3_t) * d_perm,
                "hybrid_mkn3_abelian_fiber_gated": logP3 + (float(fb_map["abelian"]) * g3_t) * d_ab,
                "hybrid_mkn3_ridge_fiber_gated": logP3 + (float(fb_map["ridge_cs"]) * g3_t) * d_rcs,
                "hybrid_mkn3_procrustes_fiber_gated": logP3 + (float(fb_map["procrustes"]) * g3_t) * d_proc,
                "hybrid_mkn3_sem_base_only": logP3 + b_base_only * d_base,
                "hybrid_mkn3_full_fiber_bundle": logP3 + j3_bb * d_base + (j3_bf * g3_t) * d_proc,
                "hybrid_mkn3_full_fb_tempered": tau3_fb * logP3 + j3_bb * d_base + (j3_bf * g3_t) * d_proc,
                "symbolic_mkn_4gram": logP4,
                "hybrid_mkn4_full_fiber_bundle": logP4 + j4_bb * d_base + (j4_bf * g4_t) * d_proc,
            }
            for nm, lg in cands.items():
                nv, t1v, t5v, mrv = _score_logits_stats(lg, tb)
                t2_buf[nm]["nll"][s0:s1] = nv
                t2_buf[nm]["top1"][s0:s1] = t1v
                t2_buf[nm]["top5"][s0:s1] = t5v
                t2_buf[nm]["mrr"][s0:s1] = mrv

    for nm in t2_names:
        rec, cn = summarize_arm(
            t2_buf[nm]["nll"], chunk_offsets, in_k_mask,
            t2_buf[nm]["top1"], t2_buf[nm]["top5"], t2_buf[nm]["mrr"],
        )
        arms_res[nm] = rec
        chunk_nlls[nm] = cn
        print(f"  [T2 {nm:<34}] NLL={rec['nll_overall']:.4f} PPL={rec['ppl_overall']:7.2f} | T1={rec['top1']*100:5.2f}% MRR={rec['mrr']:.4f}", flush=True)

    print(
        f"Full-277k float32 probability-sum audit: MKN-3 max_err={max_p3_sum_err_all:.3e}, MKN-4 max_err={max_p4_sum_err_all:.3e}",
        flush=True,
    )

    # 3-Arm MPS float32 vs CPU float64 exact parity audit on first 2,048 transitions!
    print("\n--- 3-Arm MPS float32 vs CPU float64 Exact Parity Audit (2,048 transitions) ---", flush=True)
    K_par = 2048
    p_uni_64 = np.exp(log_uni.astype(np.float64))
    p_uni_64 = p_uni_64 / float(np.sum(p_uni_64))
    P_uni_2k = np.broadcast_to(p_uni_64[None, :], (K_par, V))
    P3_2k, g3_2k = build_exact_mkn_prob_batch(mkn3, all_cur[:K_par], mkn3.ctx2_idx[:K_par], dtype=np.float64)
    P4_2k, g4_2k = build_exact_mkn_prob_batch(
        mkn3, all_cur[:K_par], mkn3.ctx2_idx[:K_par], mkn4=mkn4, ctx3_batch=mkn4.ctx3_idx[:K_par], dtype=np.float64
    )

    sc_sa_64 = score_gibbs_fiber_bundle_cpu64(
        P_uni_2k, all_tgt[:K_par], W_in, B_sem=B_sem[:K_par], F_fib=F_proc_sa[:K_par],
        tau_base=1.0, beta_base=sa_bb, beta_fib=sa_bf,
    )
    sc_m3_64 = score_gibbs_fiber_bundle_cpu64(
        P3_2k, all_tgt[:K_par], W_in, B_sem=B_sem[:K_par], F_fib=F_proc_h[:K_par], gate_fib=g3_2k,
        tau_base=1.0, beta_base=j3_bb, beta_fib=j3_bf,
    )
    sc_m4_64 = score_gibbs_fiber_bundle_cpu64(
        P4_2k, all_tgt[:K_par], W_in, B_sem=B_sem[:K_par], F_fib=F_proc_h[:K_par], gate_fib=g4_2k,
        tau_base=1.0, beta_base=j4_bb, beta_fib=j4_bf,
    )

    parity = {}
    for pname, mps_v, ref_d in [
        ("sa_fiber_bundle", t1_buf["sa_fiber_bundle"]["nll"][:K_par], sc_sa_64),
        ("hybrid_mkn3_full_fiber_bundle", t2_buf["hybrid_mkn3_full_fiber_bundle"]["nll"][:K_par], sc_m3_64),
        ("hybrid_mkn4_full_fiber_bundle", t2_buf["hybrid_mkn4_full_fiber_bundle"]["nll"][:K_par], sc_m4_64),
    ]:
        parity[pname] = {
            "abs_mean_nll_diff_2048": float(f"{abs(float(np.mean(mps_v)) - float(np.mean(ref_d['nll']))):.3e}"),
            "max_token_nll_diff_2048": float(f"{float(np.max(np.abs(mps_v - ref_d['nll']))):.3e}"),
            "cpu64_max_gibbs_norm_err": float(f"{ref_d['max_gibbs_norm_err']:.3e}"),
        }
        print(f"  [Parity {pname:<30}] {parity[pname]}", flush=True)

    # =========================================================================
    # 12 Pre-Registered Exact 2^20 DP Wilcoxon + Holm-12 Contrasts (20 Chunks)
    # =========================================================================
    contrast_specs = [
        ("H1_sa_fb_vs_sa_proc", "sa_fiber_bundle", "sa_procrustes_fiber"),
        ("H2_sa_fb_vs_sa_fb_uncentered", "sa_fiber_bundle", "sa_fiber_bundle_uncentered"),
        ("H3_sa_fb_relax_vs_sa_fb", "sa_fiber_bundle_plus_relax", "sa_fiber_bundle"),
        ("H4_hyb_mkn3_fb_vs_kn3_d075", "hybrid_mkn3_full_fiber_bundle", "symbolic_kn_trigram_d075"),
        ("H5_hyb_mkn3_fb_vs_mkn3", "hybrid_mkn3_full_fiber_bundle", "symbolic_mkn_trigram"),
        ("H6_hyb_mkn3_fb_vs_rand_null", "hybrid_mkn3_full_fiber_bundle", "hybrid_mkn3_random_sphere_null"),
        ("H7_hyb_mkn3_fb_vs_static_cc", "hybrid_mkn3_full_fiber_bundle", "hybrid_mkn3_static_cc_gated"),
        ("H8_hyb_mkn3_fb_vs_sem_base_only", "hybrid_mkn3_full_fiber_bundle", "hybrid_mkn3_sem_base_only"),
        ("H9_hyb_mkn3_fb_vs_proc_fiber_only", "hybrid_mkn3_full_fiber_bundle", "hybrid_mkn3_procrustes_fiber_gated"),
        ("H10_hyb_proc_vs_abelian_fiber", "hybrid_mkn3_procrustes_fiber_gated", "hybrid_mkn3_abelian_fiber_gated"),
        ("H11_hyb_proc_vs_ridge_fiber", "hybrid_mkn3_procrustes_fiber_gated", "hybrid_mkn3_ridge_fiber_gated"),
        ("H12_hyb_mkn4_fb_vs_mkn4", "hybrid_mkn4_full_fiber_bundle", "symbolic_mkn_4gram"),
    ]
    raw_ps = []
    contrasts: Dict[str, Any] = {}
    print("\n--- 12 Pre-Registered Exact 2^20 DP Wilcoxon + Holm-12 Contrasts (20 Disjoint Chunks) ---", flush=True)
    for cid, a_arm, b_arm in contrast_specs:
        diff = chunk_nlls[b_arm] - chunk_nlls[a_arm]
        p_2s = exact_wilcoxon_signed_rank_two_sided(diff)
        raw_ps.append(p_2s)
        contrasts[cid] = {
            "arm_a": a_arm,
            "arm_b": b_arm,
            "delta_nll_reduction": round(float(np.mean(diff)), 6),
            "delta_ppl": round(arms_res[a_arm]["ppl_overall"] - arms_res[b_arm]["ppl_overall"], 2),
            "wins_a_better": int(np.sum(diff > 1e-12)),
            "ties": int(np.sum(np.abs(diff) <= 1e-12)),
            "losses_b_better": int(np.sum(diff < -1e-12)),
            "p_wilcoxon_exact_2s": float(f"{p_2s:.3e}"),
        }
    for (cid, _, _), ph in zip(contrast_specs, holm_adjust(raw_ps)):
        contrasts[cid]["p_holm12"] = float(f"{ph:.3e}")
        st = contrasts[cid]
        print(
            f"  [{cid:<36}] dNLL={st['delta_nll_reduction']:+.5f} dPPL={st['delta_ppl']:+7.2f} "
            f"W/T/L={st['wins_a_better']}/{st['ties']}/{st['losses_b_better']} p_holm12={st['p_holm12']:.2e}",
            flush=True,
        )

    finished_utc = datetime.now(timezone.utc).isoformat()
    results = {
        "version": "fiber_bundle_50k_lm_1.0.0",
        "run_started_utc": started_utc,
        "run_finished_utc": finished_utc,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": {
            "preregistration_sha256": sha256_file(PREREG_MD),
            "fiber_bundle_lm_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "fiber_bundle_lm.py"),
            "procrustes_gauge_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "procrustes_gauge.py"),
            "val_calibration_sha256": sha256_file(CAL_JSON),
            "prev_val_calibration_sha256": sha256_file(PREV_CAL_JSON),
            "bench_script_sha256": sha256_file(Path(__file__).resolve()),
            "atlas_cache_sha256": sha256_file(CACHE_DIR / "cc_dirjw_p05_80st_s911.npz"),
            "trigram_uw_cache_sha256": sha256_file(CACHE_DIR / "wt103_trigram_stats_k2000_uw.npz"),
        },
        "locked_hyperparameters_val_only": hp,
        "train_exact_mkn_discounts": cal["train_exact_mkn_discounts"],
        "test_partition": {
            "n_articles_test": len(test_articles),
            "n_disjoint_chunks": 20,
            "chunk_article_counts": chunk_art_counts,
            "chunk_transition_counts": chunk_lens,
            "total_eval_transitions": N,
            "top2000_op_coverage": round(float(np.mean(in_k_mask)), 6),
        },
        "verification_audits": {
            "causality_max_future_leak": causality_max_leak,
            "mkn3_20ctx_float64_max_sum_err": float(f"{mkn3_20ctx_f64_err:.3e}"),
            "mkn4_20ctx_float64_max_sum_err": float(f"{mkn4_20ctx_f64_err:.3e}"),
            "mkn3_all277k_float32_max_sum_err": float(f"{max_p3_sum_err_all:.3e}"),
            "mkn4_all277k_float32_max_sum_err": float(f"{max_p4_sum_err_all:.3e}"),
            "mps_vs_cpu64_parity_2048": parity,
        },
        "arms": arms_res,
        "preregistered_contrasts_12": contrasts,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"[{finished_utc}] === Track A Confirmatory Benchmark COMPLETE in {results['total_elapsed_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()

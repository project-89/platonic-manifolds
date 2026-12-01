#!/usr/bin/env python3
"""
Wave 14 Empirical Suite — Pillars W3, W4, W5 (Round-3 Audited Remediation, CPU float64 Only)
=============================================================================================
Preserves all R2 W3-a / W3-b fixes verbatim and closes the remaining Neon Xhigh R2 audit
findings (R2-P1-1, R2-P1-3, R2-P2-4):
  - R2-P1-3 / W4: Decomposes own-midpoint (`m_new`) reflection into matched independent
    unsupervised routing, oracle domain routing (`W4-b`), unsupervised `K=1` routing (`W4-b`),
    and a 100-draw `own_midpoint + random_P` geometric floor with paired randomization p-values.
  - R2-P1-1 / W5: Removes the accidental `- W_CONF_MEM` effective-alpha shift so every arm runs
    its exact literal parameter (`alpha = -1.0`, `0.0`, `0.5 c^2`, exact `(c^2, 1/c^2)` Goldilocks,
    `1/c^2 + 1.0`), cleanly separating deterministic/analytic basin checks from stochastic inference.
  - R2-P2-4 / W5: Verifies BOTH true central finite-difference Hessian curvature (`curv_fd`) and
    directional force derivative (`curv_exact_dir`), and labels `_householder_transport` accurately
    as a minimal O(128) Householder reflection (`det = -1`).

All R1 and R2 scripts, JSONs, and logs remain preserved untouched on disk.
Zero neural networks, zero backpropagation, zero autograd, zero SGD, 0 MPS bytes.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from transformers import AutoTokenizer

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent
WAYFARING_ROOT = ROOT.parents[3]
_PLATONIC_CANDIDATES = [
    ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds",
    ROOT.parents[3] / "coherence-lattice" / "platonic-manifolds",
]
PLATONIC_ROOT = next(p for p in _PLATONIC_CANDIDATES if (p / "zero_nn").exists())
CACHE_DIR = ROOT / "cache"
PREREG_MD = ROOT / "PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md"
PREREG_R2_MD = ROOT / "PREREGISTRATION_WAVE14_R2_ADDENDUM.md"
OUT_JSON = ROOT / "results_wave14_w3_w4_w5_symbolic_r3.json"
GPT2_SNAP = Path.home() / ".cache" / "huggingface" / "hub" / "models--gpt2" / "snapshots" / "607a30d783dfa663caf39e06633721c8d4cfcd7e"

if str(PLATONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATONIC_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zero_nn import (
    apply_affine_reflection,
    asymmetric_whitened_cosine,
    block_diag_orthogonal,
    contrastive_basin_energy,
    contrastive_spherical_gradient_force,
    contrastive_spherical_relaxation,
    fit_abelian_torus_u1,
    fit_affine_domain_reflections,
    fit_procrustes_orthogonal,
    fit_ridge_linear_operator,
    fit_symmetric_mahalanobis_whitener,
    fold_sequence_with_r_super,
    holm_adjust,
    real_schur_torus_basis,
    route_and_apply_affine_reflection,
    row_l2_normalize,
    symmetric_mahalanobis_cosine,
)
from organ4_pillar1_r_super_npd import exact_wilcoxon_signed_rank_two_sided
from track_b_probes import (
    CAL_NOUNS_40,
    CAL_VERBS_16,
    TEST_NOUNS_40,
    TEST_VERBS_16,
    build_b2_intrinsic_role_splits,
    build_b3_antonym_splits,
)
from bench_track_b_compositional_algebra import (
    _unsupervised_spherical_clusters,
    peel_real_english_npd,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_parse(repo: Path, ref: str = "HEAD") -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", ref], text=True).strip()


def paired_bootstrap_ci_p(
    diff: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 14099,
) -> Dict[str, Any]:
    """
    Cluster-level paired bootstrap: returns sample mean, 95% percentile bootstrap CI,
    and two-sided Rademacher sign-flip permutation / centered Monte Carlo p-value.
    """
    d = np.asarray(diff, dtype=np.float64).ravel()
    n = len(d)
    obs = float(np.mean(d))
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(d[idx], axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
    # Two-sided paired sign-flip randomization p-value (exact under symmetric null)
    signs = rng.choice([-1.0, 1.0], size=(int(n_boot), n))
    null_means = np.mean(signs * d[None, :], axis=1)
    p_2s = float((np.sum(np.abs(null_means) >= abs(obs) - 1e-15) + 1) / (n_boot + 1))
    return {
        "mean_diff": obs,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_raw": p_2s,
        "n_clusters": int(n),
    }


def paired_wilcoxon_20(a: np.ndarray, b: np.ndarray, higher_is_better: bool = True) -> Dict[str, Any]:
    diff = (a - b) if higher_is_better else (b - a)
    p_raw = float(exact_wilcoxon_signed_rank_two_sided(diff))
    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_gain": float(np.mean(diff)),
        "wins": int(np.sum(diff > 0)),
        "ties": int(np.sum(diff == 0)),
        "losses": int(np.sum(diff < 0)),
        "p_raw": p_raw,
    }


def dist_stats(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)),
        "median": float(np.median(a)),
        "q25": float(np.quantile(a, 0.25)),
        "q75": float(np.quantile(a, 0.75)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


# =============================================================================
# PILLAR W3-a — REAL 50K ENGLISH NESTED CLAUSES (TRUE BLOCK-ORTHOGONAL I_o (+) Q_in!)
# =============================================================================


def run_pillar_w3a(U64: np.ndarray, W64: np.ndarray, gpt2_tok: Any) -> Dict[str, Any]:
    print("\n=== [Pillar W3-a R2] Real 50K English Nested Clauses (True Block-Orthogonal I_32 (+) Q_32 + 5-Fold CV + Noun Clustering) ===", flush=True)
    splits = build_b2_intrinsic_role_splits()
    cal_d0 = splits["cal_d0"]
    cal_d1 = splits["cal_d1"]
    test_d1 = splits["test_d1"]
    test_d2 = splits["test_d2"]

    all_words = list(CAL_NOUNS_40) + list(TEST_NOUNS_40) + list(CAL_VERBS_16) + list(TEST_VERBS_16)
    word_to_id = {}
    for w in all_words:
        tids = gpt2_tok.encode(" " + w, add_special_tokens=False)
        assert len(tids) == 1, f"Not single token: {w}"
        word_to_id[w] = tids[0]

    noun_to_id = {w: word_to_id[w] for w in list(CAL_NOUNS_40) + list(TEST_NOUNS_40)}
    test_noun_ids = np.array([noun_to_id[w] for w in TEST_NOUNS_40], dtype=np.int64)
    test_verb_ids = np.array([word_to_id[w] for w in TEST_VERBS_16], dtype=np.int64)
    test_noun_idx = {w: i for i, w in enumerate(TEST_NOUNS_40)}
    cal_noun_ids = np.array([noun_to_id[w] for w in CAL_NOUNS_40], dtype=np.int64)

    # Top-12 unsupervised SVD of frozen 50K active U_out -> embedded into explicit 32D outer (+) 32D inner = 64D!
    active = np.linalg.norm(U64, axis=1) > 1e-12
    gram_u = U64[active].T @ U64[active]
    evals, evecs = np.linalg.eigh(0.5 * (gram_u + gram_u.T))
    V12 = evecs[:, np.argsort(evals)[::-1][:12]]
    E_real_50k = row_l2_normalize(U64 @ V12)  # (50257, 12)

    d_e = 12
    D_blk = 32
    D = 64
    rng_p = np.random.default_rng(14031)
    # Explicit orthogonal bases strictly inside outer 32D block [0:32] and inner 32D block [32:64]!
    Qo_basis, _ = np.linalg.qr(rng_p.standard_normal((D_blk, D_blk)))
    Qi_basis, _ = np.linalg.qr(rng_p.standard_normal((D_blk, D_blk)))
    P_out_slots = [Qo_basis[0:d_e, :], Qo_basis[d_e : 2 * d_e, :]]  # MatS, MatO inside R^32
    P_in_slots = [Qi_basis[0:d_e, :], Qi_basis[d_e : 2 * d_e, :]]   # EmbS, EmbO inside R^32
    # Lifted 64D slot matrices for dense O(64) / flat / BOW comparators
    P64 = [
        np.hstack([P_out_slots[0], np.zeros((d_e, D_blk))]),
        np.hstack([P_out_slots[1], np.zeros((d_e, D_blk))]),
        np.hstack([np.zeros((d_e, D_blk)), P_in_slots[0]]),
        np.hstack([np.zeros((d_e, D_blk)), P_in_slots[1]]),
    ]

    def _z32_out(tid: int) -> np.ndarray:
        return E_real_50k[tid] @ P_out_slots[0]

    def _z32_in(tid: int) -> np.ndarray:
        return E_real_50k[tid] @ P_in_slots[0]

    def _z64_out(tid: int) -> np.ndarray:
        return np.concatenate([_z32_out(tid), np.zeros(D_blk, dtype=np.float64)])

    def _z64_in(tid: int) -> np.ndarray:
        return np.concatenate([np.zeros(D_blk, dtype=np.float64), _z32_in(tid)])

    def _z64_both(tid: int) -> np.ndarray:
        return np.concatenate([_z32_out(tid), _z32_in(tid)]) / math.sqrt(2.0)

    # Unsupervised k=6 spherical Lloyd clustering strictly on calibration words
    cal_func_toks = [gpt2_tok.encode(s, add_special_tokens=False)[0] for s in ("The", " the", " that", ".")]
    cal_verb_ids = [word_to_id[v] for v in CAL_VERBS_16]
    cal_tok_ids = list(cal_noun_ids.tolist()) + cal_verb_ids + cal_func_toks
    X_cl = row_l2_normalize(np.hstack([U64[cal_tok_ids], W64[cal_tok_ids]]))
    _, cents_cl = _unsupervised_spherical_clusters(X_cl, 6)
    rel_tok_ids = {gpt2_tok.encode(" that", add_special_tokens=False)[0]}

    def _tok_cluster(tid: int) -> int:
        v = np.concatenate([U64[tid], W64[tid]])
        vn = float(np.linalg.norm(v))
        if vn > 1e-12:
            v = v / vn
        return int(np.argmax(cents_cl @ v))

    n_ops = 6

    def _run_seq_dim(tks: List[int], ops: List[int], R_ops: np.ndarray, z_fn) -> np.ndarray:
        dim = R_ops.shape[1]
        h = np.zeros(dim, dtype=np.float64)
        for tid, op in zip(tks, ops):
            h = (h + z_fn(tid)) @ R_ops[op]
        return h

    def _fit_gs_dim(dataset: List[Tuple[List[int], List[int], np.ndarray]], dim: int, z_fn, n_sweeps: int = 28, seed_gs: int = 14032) -> np.ndarray:
        rng = np.random.default_rng(seed_gs)
        R_ops = np.array([fit_procrustes_orthogonal(np.eye(dim) + 0.05 * rng.standard_normal((dim, dim))) for _ in range(n_ops)])

        def _obj(Ro: np.ndarray) -> float:
            return float(sum(np.dot(_run_seq_dim(tks, ops, Ro, z_fn), y) for tks, ops, y in dataset))

        cur_o = _obj(R_ops)
        nf = float(max(len(dataset), 1))
        for _ in range(n_sweeps):
            for k in range(n_ops):
                M_k = np.zeros((dim, dim), dtype=np.float64)
                hit = False
                for tks, ops, y in dataset:
                    L = len(tks)
                    ub = np.zeros((L, dim), dtype=np.float64)
                    h = np.zeros(dim, dtype=np.float64)
                    for t in range(L):
                        ub[t] = h + z_fn(tks[t])
                        h = ub[t] @ R_ops[ops[t]]
                    bv = y.copy()
                    for t in range(L - 1, -1, -1):
                        if ops[t] == k:
                            hit = True
                            M_k += np.outer(ub[t], bv)
                        bv = bv @ R_ops[ops[t]].T
                if not hit or float(np.linalg.norm(M_k, ord="fro")) < 1e-12:
                    continue
                for damp in (0.0, 0.25, 1.0, 4.0, 16.0):
                    Rk = fit_procrustes_orthogonal(M_k + (damp * nf) * R_ops[k])
                    R_old = R_ops[k]
                    R_ops[k] = Rk
                    co = _obj(R_ops)
                    if co >= cur_o - 1e-12:
                        cur_o = co
                        break
                    R_ops[k] = R_old
        return R_ops

    # Build calibration datasets strictly on cal nouns & verbs
    d0_32, in_32, d0_64, in_64, d1_out_flat, d1_in_flat = [], [], [], [], [], []
    for ex in cal_d0:
        tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
        ops = [_tok_cluster(t) for t in tks]
        y32 = (E_real_50k[noun_to_id[ex["matrix_subj"]]] @ P_out_slots[0] + E_real_50k[noun_to_id[ex["matrix_obj"]]] @ P_out_slots[1]) / math.sqrt(2.0)
        d0_32.append((tks, ops, y32))
        d0_64.append((tks, ops, np.concatenate([y32, np.zeros(D_blk)])))

    for ex in cal_d1:
        tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
        ops = [_tok_cluster(t) for t in tks]
        y_out32 = (E_real_50k[noun_to_id[ex["matrix_subj"]]] @ P_out_slots[0] + E_real_50k[noun_to_id[ex["matrix_obj"]]] @ P_out_slots[1]) / math.sqrt(2.0)
        y_in32 = (E_real_50k[noun_to_id[ex["emb_subj"]]] @ P_in_slots[0] + E_real_50k[noun_to_id[ex["emb_obj"]]] @ P_in_slots[1]) / math.sqrt(2.0)
        d1_out_flat.append((tks, ops, np.concatenate([y_out32, np.zeros(D_blk)])))
        d1_in_flat.append((tks, ops, np.concatenate([np.zeros(D_blk), y_in32])))
        peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rel_tok_ids, tau_gain=-0.10)
        if peel["depth"] == 1:
            cl = peel["clauses"][0]
            in_tks = [cl["head_tok"]] + cl["span_toks"]
            in_ops = [_tok_cluster(t) for t in in_tks]
            in_32.append((in_tks, in_ops, y_in32))
            in_64.append((in_tks, in_ops, np.concatenate([np.zeros(D_blk), y_in32])))

    # 1. TRUE Wave 14 Thm 3 Block-Orthogonal O(32) (+) O(32) Operators lifted via `block_diag_orthogonal`!
    Q_out32 = _fit_gs_dim(d0_32, D_blk, _z32_out, n_sweeps=28, seed_gs=14032)
    Q_in32 = _fit_gs_dim(in_32, D_blk, _z32_in, n_sweeps=28, seed_gs=14033)
    I32 = np.eye(D_blk, dtype=np.float64)
    M_out_blk = np.array([block_diag_orthogonal(Q_out32[k], I32) for k in range(n_ops)])
    M_in_blk = np.array([block_diag_orthogonal(I32, Q_in32[k]) for k in range(n_ops)])

    # Fit R_locked_32 strictly inside outer 32D subspace, lifted as `R_locked_32 (+) I_32`!
    Hb32, Hn32 = [], []
    for ex in cal_d1:
        tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
        peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rel_tok_ids, tau_gain=-0.10)
        if peel["depth"] != 1:
            continue
        skel = peel["skeleton"]
        sk_ops = [_tok_cluster(t) for t in skel]
        site = next((p for p, lst in enumerate(peel["attached_spans"]) if lst), -1)
        if site < 0:
            continue
        h_b = _run_seq_dim(skel[: site + 1], sk_ops[: site + 1], Q_out32, _z32_out)
        R_tail = np.eye(D_blk, dtype=np.float64)
        z_tail = np.zeros(D_blk, dtype=np.float64)
        for t in range(site + 1, len(skel)):
            Rt = Q_out32[sk_ops[t]]
            R_tail = R_tail @ Rt
            z_tail = (z_tail + _z32_out(skel[t])) @ Rt
        y_o32 = (E_real_50k[noun_to_id[ex["matrix_subj"]]] @ P_out_slots[0] + E_real_50k[noun_to_id[ex["matrix_obj"]]] @ P_out_slots[1]) / math.sqrt(2.0)
        Hb32.append(h_b)
        Hn32.append((y_o32 - z_tail) @ R_tail.T)
    R_locked32 = fit_procrustes_orthogonal(np.asarray(Hb32).T @ np.asarray(Hn32) + 10.0 * I32)
    M_locked_blk = block_diag_orthogonal(R_locked32, I32)

    # 2. v0.5.0 Dense O(64) NPD reference comparator (explicit comparison against Wave 14 block-orthogonal!)
    R_dense_out = _fit_gs_dim(d0_64, D, _z64_out, n_sweeps=28, seed_gs=14036)
    R_dense_in = _fit_gs_dim(in_64, D, _z64_in, n_sweeps=28, seed_gs=14037)
    Hb64, Hn64 = [], []
    for ex in cal_d1:
        tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
        peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rel_tok_ids, tau_gain=-0.10)
        if peel["depth"] != 1:
            continue
        skel = peel["skeleton"]
        sk_ops = [_tok_cluster(t) for t in skel]
        site = next((p for p, lst in enumerate(peel["attached_spans"]) if lst), -1)
        if site < 0:
            continue
        h_b = _run_seq_dim(skel[: site + 1], sk_ops[: site + 1], R_dense_out, _z64_out)
        R_tail = np.eye(D, dtype=np.float64)
        z_tail = np.zeros(D, dtype=np.float64)
        for t in range(site + 1, len(skel)):
            Rt = R_dense_out[sk_ops[t]]
            R_tail = R_tail @ Rt
            z_tail = (z_tail + _z64_out(skel[t])) @ Rt
        y_o64 = np.concatenate([(E_real_50k[noun_to_id[ex["matrix_subj"]]] @ P_out_slots[0] + E_real_50k[noun_to_id[ex["matrix_obj"]]] @ P_out_slots[1]) / math.sqrt(2.0), np.zeros(D_blk)])
        Hb64.append(h_b)
        Hn64.append((y_o64 - z_tail) @ R_tail.T)
    R_locked64 = fit_procrustes_orthogonal(np.asarray(Hb64).T @ np.asarray(Hn64) + 10.0 * np.eye(D))

    # 3. Fair 2-vector flat comparator (zero clause folding!) + BOW floor
    R_flat_out = _fit_gs_dim(d0_64 + d1_out_flat, D, _z64_out, n_sweeps=28, seed_gs=14034)
    R_flat_in = _fit_gs_dim(d1_in_flat, D, _z64_in, n_sweeps=28, seed_gs=14035)
    X_bow_cal = np.vstack([np.mean(np.vstack([_z64_both(tid) for tid in tks]), axis=0) for tks, _, _ in d1_out_flat])
    Y_bow_cal = np.vstack([(y1 + y2) / math.sqrt(2.0) for (_, _, y1), (_, _, y2) in zip(d1_out_flat, d1_in_flat)])
    W_bow = fit_procrustes_orthogonal(X_bow_cal.T @ Y_bow_cal + 1e-4 * np.eye(D))

    # 4. Wave 14-A Symmetric Mahalanobis whitener: TRUE 5-fold CV on ALL `cal_d1` over exact PREREG {0.01, 0.1, 1.0, 10.0}!
    # Exclude BOTH test_noun_ids AND test_verb_ids from the bath (P2-21)!
    non_test_mask = active.copy()
    non_test_mask[test_noun_ids] = False
    non_test_mask[test_verb_ids] = False
    E_bath_train = E_real_50k[non_test_mask]
    E_cal_nouns = E_real_50k[cal_noun_ids]

    # Precompute outer projections for all cal_d1 sentences once for true 5-fold noun-disjoint CV
    cal_projs = []
    cal_true_idx = []
    cal_noun_map = {w: i for i, w in enumerate(CAL_NOUNS_40)}
    for ex in cal_d1:
        tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
        peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rel_tok_ids, tau_gain=-0.10, max_depth=2)
        skel = peel["skeleton"]
        h_o = _run_seq_dim(skel, [_tok_cluster(t) for t in skel], M_out_blk, _z64_out)
        cal_projs.append(h_o @ P64[0].T)
        cal_true_idx.append(cal_noun_map[ex["matrix_subj"]])
    cal_projs_arr = np.asarray(cal_projs, dtype=np.float64)
    cal_true_arr = np.asarray(cal_true_idx, dtype=np.int64)

    eps_grid = [0.01, 0.1, 1.0, 10.0]  # Verbatim PREREG:103!
    cv_scores: Dict[str, float] = {}
    best_eps_m, best_cv_t1 = 0.1, -1.0
    n_folds = 5
    fold_ids = np.arange(len(cal_d1)) % n_folds
    for eps_m in eps_grid:
        fold_accs = []
        for fi in range(n_folds):
            val_m = fold_ids == fi
            # Exclude cal nouns present in validation fold from bath on that fold for strict CV!
            val_n_ids = np.unique(cal_noun_ids[cal_true_arr[val_m]])
            bath_f_mask = non_test_mask.copy()
            bath_f_mask[val_n_ids] = False
            wh_f = fit_symmetric_mahalanobis_whitener(E_real_50k[bath_f_mask], eps=eps_m)
            sc_f = symmetric_mahalanobis_cosine(cal_projs_arr[val_m], E_cal_nouns, wh_f["W_inv_sqrt"])
            fold_accs.append(float(np.mean(np.argmax(sc_f, axis=1) == cal_true_arr[val_m])))
        mean_cv = float(np.mean(fold_accs))
        cv_scores[str(eps_m)] = mean_cv
        if mean_cv > best_cv_t1:
            best_cv_t1, best_eps_m = mean_cv, eps_m
    wh_best = fit_symmetric_mahalanobis_whitener(E_bath_train, eps=best_eps_m)
    print(f"  [W3-a 5-fold CV] eps={best_eps_m} (cond={wh_best['cond_number']:.2f}, 5-fold cal_t1={100*best_cv_t1:.1f}%, cv={cv_scores})", flush=True)

    E_test_de = E_real_50k[test_noun_ids]

    def _decode(proj_vec: np.ndarray, true_w: str, cand_ws: List[str], mode: str) -> Tuple[float, float]:
        q = proj_vec[None, :]
        c_mat = np.vstack([E_real_50k[noun_to_id[w]] for w in cand_ws])
        if mode == "mahal":
            c_scores = symmetric_mahalanobis_cosine(q, c_mat, wh_best["W_inv_sqrt"])[0]
            all_sc = symmetric_mahalanobis_cosine(q, E_test_de, wh_best["W_inv_sqrt"])[0]
        elif mode == "asym":
            c_scores = asymmetric_whitened_cosine(q, c_mat, wh_best["G_inv"])[0]
            all_sc = asymmetric_whitened_cosine(q, E_test_de, wh_best["G_inv"])[0]
        else:
            q_u = row_l2_normalize(q)
            c_scores = (q_u @ c_mat.T)[0]
            all_sc = (q_u @ E_test_de.T)[0]
        t_idx = cand_ws.index(true_w)
        mx = float(np.max(c_scores))
        in_sent = (1.0 / float(np.sum(c_scores >= mx - 1e-12))) if c_scores[t_idx] >= mx - 1e-12 else 0.0
        top1_40 = 1.0 if int(np.argmax(all_sc)) == test_noun_idx[true_w] else 0.0
        return in_sent, top1_40

    arm_names = [
        "wave14_block_orth_I32_Q32_mahal",
        "wave14_block_orth_I32_Q32_cos",
        "ctrl_span_deletion_only",
        "ctrl_2vec_flat_procrustes",
        "ctrl_asym_whitened_collapse",
        "v05_npd_dense_O64_cos",
        "real_en_bow_mean",
    ]

    out_splits: Dict[str, Any] = {}
    vec_store: Dict[str, Dict[str, Any]] = {}
    max_outer_drift_during_inner = 0.0

    for depth_tag, split_exs in [("test_d1", test_d1), ("test_d2", test_d2)]:
        res_s: Dict[str, Any] = {}
        vecs_s: Dict[str, Any] = {"_mat_subj_ids": np.array([test_noun_idx[ex["matrix_subj"]] for ex in split_exs], dtype=np.int32)}
        for arm in arm_names:
            ms_in, mo_in, es_in, eo_in, j_in = [], [], [], [], []
            ms_40, es_40, m40_mean, j_40 = [], [], [], []
            for ex in split_exs:
                tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
                ops = [_tok_cluster(t) for t in tks]
                if depth_tag == "test_d1":
                    n1 = ex["matrix_subj"]
                    n2 = ex["emb_obj"] if ex["emb_subj"] == n1 else ex["emb_subj"]
                    n3 = ex["matrix_obj"]
                    mat_cands, emb_cands = [n1, n2, n3], [n1, n2]
                    true_es, true_eo = ex["emb_subj"], ex["emb_obj"]
                else:
                    n1, n4 = ex["matrix_subj"], ex["matrix_obj"]
                    n2 = ex["outer_emb_obj"] if ex["outer_emb_subj"] == n1 else ex["outer_emb_subj"]
                    n3 = ex["inner_emb_obj"] if ex["inner_emb_subj"] == n2 else ex["inner_emb_subj"]
                    mat_cands, emb_cands = [n1, n2, n3, n4], [n2, n3]
                    true_es, true_eo = ex["inner_emb_subj"], ex["inner_emb_obj"]

                if arm in ("wave14_block_orth_I32_Q32_mahal", "wave14_block_orth_I32_Q32_cos", "ctrl_span_deletion_only", "ctrl_asym_whitened_collapse"):
                    apply_rs = arm != "ctrl_span_deletion_only"
                    peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rel_tok_ids, tau_gain=-0.10, max_depth=2)
                    skel = peel["skeleton"]
                    sk_ops = [_tok_cluster(t) for t in skel]
                    # Step A: outer skeleton transport via Q_out (+) I_32 with associative R_locked (+) I_32!
                    X_v, R_v, spans_v, lock_v = [], [], [], []
                    for pos_i, tid in enumerate(skel):
                        X_v.append(_z64_out(tid))
                        R_v.append(M_out_blk[sk_ops[pos_i]])
                        if peel["attached_spans"][pos_i]:
                            sp_idx = len(X_v)
                            X_v.append(np.zeros(D, dtype=np.float64))
                            R_comp = np.eye(D, dtype=np.float64)
                            for _ in peel["attached_spans"][pos_i]:
                                R_comp = R_comp @ M_locked_blk
                            R_v.append(R_comp)
                            spans_v.append((sp_idx, sp_idx))
                            lock_v.append(R_comp)
                    fres = fold_sequence_with_r_super(
                        np.asarray(X_v), np.asarray(R_v), spans=spans_v,
                        r_locked_override=lock_v, apply_r_super=apply_rs, inject_super_state=False,
                    )
                    h_unified = fres.outer_state.copy()
                    h_out_before_inner = h_unified[:D_blk].copy()
                    # Step B: inner clause transport on THE SAME unified 64D state via I_32 (+) Q_in!
                    in_tks = ([peel["clauses"][0]["head_tok"]] + peel["clauses"][0]["span_toks"]) if peel["clauses"] else tks
                    for tid_i in in_tks:
                        h_unified = (h_unified + _z64_in(tid_i)) @ M_in_blk[_tok_cluster(tid_i)]
                    max_outer_drift_during_inner = max(max_outer_drift_during_inner, float(np.linalg.norm(h_unified[:D_blk] - h_out_before_inner)))
                    h_out = h_unified
                    h_in = h_unified
                    dmode = "mahal" if arm == "wave14_block_orth_I32_Q32_mahal" else ("asym" if arm == "ctrl_asym_whitened_collapse" else "cos")
                elif arm == "v05_npd_dense_O64_cos":
                    peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rel_tok_ids, tau_gain=-0.10, max_depth=2)
                    skel = peel["skeleton"]
                    sk_ops = [_tok_cluster(t) for t in skel]
                    X_v, R_v, spans_v, lock_v = [], [], [], []
                    for pos_i, tid in enumerate(skel):
                        X_v.append(_z64_out(tid))
                        R_v.append(R_dense_out[sk_ops[pos_i]])
                        if peel["attached_spans"][pos_i]:
                            sp_idx = len(X_v)
                            X_v.append(np.zeros(D, dtype=np.float64))
                            R_comp = np.eye(D, dtype=np.float64)
                            for _ in peel["attached_spans"][pos_i]:
                                R_comp = R_comp @ R_locked64
                            R_v.append(R_comp)
                            spans_v.append((sp_idx, sp_idx))
                            lock_v.append(R_comp)
                    fres = fold_sequence_with_r_super(
                        np.asarray(X_v), np.asarray(R_v), spans=spans_v,
                        r_locked_override=lock_v, apply_r_super=True, inject_super_state=False,
                    )
                    h_out = fres.outer_state
                    in_tks = ([peel["clauses"][0]["head_tok"]] + peel["clauses"][0]["span_toks"]) if peel["clauses"] else tks
                    h_in = _run_seq_dim(in_tks, [_tok_cluster(t) for t in in_tks], R_dense_in, _z64_in)
                    dmode = "cos"
                elif arm == "ctrl_2vec_flat_procrustes":
                    h_out = _run_seq_dim(tks, ops, R_flat_out, _z64_out)
                    h_in = _run_seq_dim(tks, ops, R_flat_in, _z64_in)
                    dmode = "cos"
                else:
                    hb = np.mean(np.vstack([_z64_both(tid) for tid in tks]), axis=0) @ W_bow
                    h_out, h_in = hb, hb
                    dmode = "cos"

                a_ms, t_ms = _decode(h_out @ P64[0].T, ex["matrix_subj"], mat_cands, dmode)
                a_mo, _ = _decode(h_out @ P64[1].T, ex["matrix_obj"], mat_cands, dmode)
                a_es, t_es = _decode(h_in @ P64[2].T, true_es, emb_cands, dmode)
                a_eo, _ = _decode(h_in @ P64[3].T, true_eo, emb_cands, dmode)
                ms_in.append(a_ms); mo_in.append(a_mo); es_in.append(a_es); eo_in.append(a_eo)
                j_in.append(1.0 if (a_ms >= 0.99 and a_es >= 0.99) else 0.0)
                ms_40.append(t_ms); es_40.append(t_es)
                m40_mean.append(0.5 * (t_ms + t_es))
                j_40.append(1.0 if (t_ms >= 0.99 and t_es >= 0.99) else 0.0)

            res_s[arm] = {
                "mat_subj_in": float(np.mean(ms_in)),
                "mat_obj_in": float(np.mean(mo_in)),
                "emb_subj_in": float(np.mean(es_in)),
                "emb_obj_in": float(np.mean(eo_in)),
                "joint_in": float(np.mean(j_in)),
                "mat_subj_40way": float(np.mean(ms_40)),
                "emb_subj_40way": float(np.mean(es_40)),
                "mean_40way_top1": float(np.mean(m40_mean)),
                "joint_40way": float(np.mean(j_40)),
            }
            vecs_s[arm] = {"joint_in": np.array(j_in), "mean_40way": np.array(m40_mean)}
            print(
                f"  [W3-a {depth_tag} {arm:32s}] MatS={100*res_s[arm]['mat_subj_in']:5.1f}% EmbS={100*res_s[arm]['emb_subj_in']:5.1f}% "
                f"Joint={100*res_s[arm]['joint_in']:5.1f}% | 40w={100*res_s[arm]['mean_40way_top1']:4.1f}%",
                flush=True,
            )
        out_splits[depth_tag] = res_s
        vec_store[depth_tag] = vecs_s

    assert max_outer_drift_during_inner == 0.0, f"Block-orth outer drift must be 0.0, got {max_outer_drift_during_inner}"
    print(f"  [W3-a Audit] Max unified-64D outer-slot drift during I_32 (+) Q_32 inner rollout = {max_outer_drift_during_inner:.1e}", flush=True)
    return {
        "chance_baselines": {"test_d1_joint": 1.0 / 6.0, "test_d2_joint": 1.0 / 8.0, "40way": 1.0 / 40.0},
        "mahalanobis_eps_cal_5fold_cv": best_eps_m,
        "mahalanobis_5fold_cv_scores": cv_scores,
        "mahalanobis_cond_number": wh_best["cond_number"],
        "max_outer_slot_drift_during_inner": max_outer_drift_during_inner,
        "splits": out_splits,
        "_vecs": vec_store,
    }


def cluster_by_noun(vec: np.ndarray, noun_ids: np.ndarray) -> np.ndarray:
    """Aggregate sentence scores into independent noun clusters (40 test nouns, P2-20)."""
    uniq = np.unique(noun_ids)
    return np.array([float(np.mean(vec[noun_ids == u])) for u in uniq], dtype=np.float64)


# =============================================================================
# PILLAR W3-b — MULTI-STEP DEPTH L=1..8 (FAIR MATCHED DISTURBANCE, NON-ID OUTER!)
# =============================================================================


def run_pillar_w3b() -> Dict[str, Any]:
    print("\n=== [Pillar W3-b R2] Multi-Step Depth L=1..8 (Matched Disturbance + Non-Identity Outer + Exact Ridge ALS + Data-Fitted Abelian) ===", flush=True)
    D_out, D_in = 8, 8
    D = D_out + D_in
    n_ops = 4
    depths = [1, 2, 4, 6, 8]
    seeds = list(range(64001, 64021))
    arms = [
        "subspace_factored_orth_O16",
        "single_vec_contractive",
        "unconstrained_ridge",
        "commuting_abelian_norm",
        "commuting_factored_SO2x4",
    ]

    acc_matched = {a: {L: [] for L in depths} for a in arms}
    err_matched = {a: {L: [] for L in depths} for a in arms}
    acc_clean = {a: {L: [] for L in depths} for a in arms}
    err_clean = {a: {L: [] for L in depths} for a in arms}
    ridge_sv_stats = {"max_sv": [], "min_sv": [], "norm_L8": []}

    for sd in seeds:
        rng = np.random.default_rng(sd)
        E_out_all = row_l2_normalize(rng.standard_normal((32, D_out)))
        E_in_all = row_l2_normalize(rng.standard_normal((32, D_in)))
        # P1-4 FIX: BOTH outer AND inner evolve by non-identity O(8) operators! (Zero hard-coded I_8!)
        Q_out_true = np.array([np.linalg.qr(rng.standard_normal((D_out, D_out)))[0] for _ in range(n_ops)])
        Q_in_true = np.array([np.linalg.qr(rng.standard_normal((D_in, D_in)))[0] for _ in range(n_ops)])
        M_true = np.array([block_diag_orthogonal(Q_out_true[k], Q_in_true[k]) for k in range(n_ops)])

        # Multi-step ONLY training data (L in {2, 3}, ZERO 1-step anchors!) on cal entities 0..15
        cal_seqs = []
        cal_seqs_dist = []
        for _ in range(280):
            eo = int(rng.integers(0, 16))
            ei = int(rng.integers(0, 16))
            L_tr = int(rng.choice([2, 3]))
            seq_ops = [int(rng.integers(0, n_ops)) for _ in range(L_tr)]
            h0 = np.concatenate([E_out_all[eo], E_in_all[ei]]) / math.sqrt(2.0)
            h_gt = h0.copy()
            h_dist_gt = h0.copy()
            u_tr_list = []
            for op in seq_ops:
                h_gt = h_gt @ M_true[op]
                # Matched inner-clause distractor vector living strictly in inner 8D subspace (norm 0.15)
                d_in_vec = 0.15 * row_l2_normalize(rng.standard_normal((1, D_in)))[0]
                u_tr = np.concatenate([np.zeros(D_out), d_in_vec])
                u_tr_list.append(u_tr)
                h_dist_gt = h_dist_gt @ M_true[op] + u_tr
                h_dist_gt /= max(np.linalg.norm(h_dist_gt), 1e-12)
            y_noisy = h_gt + 0.05 * rng.standard_normal(D)
            y_noisy /= np.linalg.norm(y_noisy)
            y_dist_noisy = h_dist_gt + 0.05 * rng.standard_normal(D)
            y_dist_noisy /= np.linalg.norm(y_dist_noisy)
            cal_seqs.append((h0, seq_ops, y_noisy))
            cal_seqs_dist.append((h0, seq_ops, u_tr_list, y_dist_noisy))

        def _fit_block_orth_8(slice_lo: int, slice_hi: int, n_restarts: int = 3) -> np.ndarray:
            best_Q = None
            best_loss = 1e18
            for rr in range(n_restarts):
                rng_r = np.random.default_rng(sd * 100 + slice_lo * 10 + rr)
                Q_est = np.array([fit_procrustes_orthogonal(np.eye(8) + 0.25 * rng_r.standard_normal((8, 8))) for _ in range(n_ops)])
                for _ in range(30):
                    for k in range(n_ops):
                        Mk = np.zeros((8, 8))
                        for h0, sops, yn in cal_seqs:
                            st = [h0[slice_lo:slice_hi].copy()]
                            for op in sops:
                                st.append(st[-1] @ Q_est[op])
                            bv = yn[slice_lo:slice_hi].copy()
                            for t in range(len(sops) - 1, -1, -1):
                                if sops[t] == k:
                                    Mk += np.outer(st[t], bv)
                                bv = bv @ Q_est[sops[t]].T
                        if np.linalg.norm(Mk) > 1e-12:
                            Q_est[k] = fit_procrustes_orthogonal(Mk + 0.25 * Q_est[k])
                loss = 0.0
                for h0, sops, yn in cal_seqs:
                    h = h0[slice_lo:slice_hi].copy()
                    for op in sops:
                        h = h @ Q_est[op]
                    loss += float(np.sum((h - yn[slice_lo:slice_hi]) ** 2))
                if loss < best_loss:
                    best_loss = loss
                    best_Q = Q_est.copy()
            return best_Q

        # 1. Subspace-factored block-orthogonal Q_out_est (+) Q_in_est (BOTH learned from data, 3 restarts on train loss!)
        Qo_est = _fit_block_orth_8(0, D_out, n_restarts=3)
        Qi_est = _fit_block_orth_8(D_out, D, n_restarts=3)
        ops_factored = np.array([block_diag_orthogonal(Qo_est[k], Qi_est[k]) for k in range(n_ops)])

        # 2. Full O(16) contractive recurrence trained UNDER its exact alpha=0.75 + u_tr recurrence (P0-3!)
        best_Rc, best_lc = None, 1e18
        for rr in range(3):
            rng_r = np.random.default_rng(sd * 100 + 50 + rr)
            R_c = np.array([fit_procrustes_orthogonal(np.eye(D) + 0.2 * rng_r.standard_normal((D, D))) for _ in range(n_ops)])
            for _ in range(25):
                for k in range(n_ops):
                    Mk = np.zeros((D, D))
                    for h0, sops, u_tr_list, yn in cal_seqs_dist:
                        st = [h0.copy()]
                        for ti, op in enumerate(sops):
                            nxt = 0.75 * (st[-1] @ R_c[op]) + u_tr_list[ti]
                            st.append(nxt / max(np.linalg.norm(nxt), 1e-12))
                        bv = yn.copy()
                        for t in range(len(sops) - 1, -1, -1):
                            if sops[t] == k:
                                Mk += np.outer(st[t], bv)
                            bv = bv @ R_c[sops[t]].T
                    if np.linalg.norm(Mk) > 1e-12:
                        R_c[k] = fit_procrustes_orthogonal(Mk + 0.25 * R_c[k])
            lc = 0.0
            for h0, sops, u_tr_list, yn in cal_seqs_dist:
                h = h0.copy()
                for ti, op in enumerate(sops):
                    h = 0.75 * (h @ R_c[op]) + u_tr_list[ti]
                    h /= max(np.linalg.norm(h), 1e-12)
                lc += float(np.sum((h - yn) ** 2))
            if lc < best_lc:
                best_lc, best_Rc = lc, R_c.copy()
        ops_contractive = best_Rc

        # 3. Unconstrained Ridge solved via EXACT alternating least squares with `pinv(R_after)` (P1-2!)
        # Warm-start from data-fitted O(16) + 15 exact ALS sweeps with right-pseudoinverse!
        A_est = np.array([ops_contractive[k].copy() for k in range(n_ops)])
        for _ in range(15):
            for k in range(n_ops):
                Gk = np.zeros((D, D))
                Mk = np.zeros((D, D))
                for h0, sops, yn in cal_seqs:
                    L_s = len(sops)
                    st = [h0.copy()]
                    for op in sops:
                        st.append(st[-1] @ A_est[op])
                    R_after = np.eye(D)
                    for t in range(L_s - 1, -1, -1):
                        if sops[t] == k:
                            # Exact right-inverse target: st[t] @ A_k ~ yn @ pinv(R_after)
                            R_pinv = np.linalg.pinv(R_after, rcond=1e-3)
                            Gk += np.outer(st[t], st[t])
                            Mk += np.outer(st[t], yn @ R_pinv)
                        R_after = A_est[sops[t]] @ R_after
                if np.linalg.norm(Mk) > 1e-12:
                    A_cand = fit_ridge_linear_operator(Gk, Mk, reg_lam=0.5, shrink_to_identity=True)
                    A_est[k] = 0.5 * A_est[k] + 0.5 * A_cand
        ops_ridge = A_est
        for k in range(n_ops):
            sv = np.linalg.svd(ops_ridge[k], compute_uv=False)
            ridge_sv_stats["max_sv"].append(float(sv[0]))
            ridge_sv_stats["min_sv"].append(float(sv[-1]))

        # 4. Data-fitted commuting Abelian SO(2)^8 (P1-3 FIX: Q_ab learned from data-fitted O(16), NOT random!)
        Q_ab_data = real_schur_torus_basis(ops_contractive[0])
        R_ab = np.array([fit_abelian_torus_u1(ops_contractive[k], Q_basis=Q_ab_data) for k in range(n_ops)])
        for _ in range(25):
            for k in range(n_ops):
                Mk = np.zeros((D, D))
                for h0, sops, yn in cal_seqs:
                    st = [h0.copy()]
                    for op in sops:
                        st.append(st[-1] @ R_ab[op])
                    bv = yn.copy()
                    for t in range(len(sops) - 1, -1, -1):
                        if sops[t] == k:
                            Mk += np.outer(st[t], bv)
                        bv = bv @ R_ab[sops[t]].T
                if np.linalg.norm(Mk) > 1e-12:
                    R_ab[k] = fit_abelian_torus_u1(Mk + 0.25 * R_ab[k], Q_basis=Q_ab_data)
        ops_abelian = R_ab

        # 5. Even stronger block-factored commuting Abelian SO(2)^4 (+) SO(2)^4 (data-fitted Q_out/Q_in Schur bases!)
        Qo_ab_b = real_schur_torus_basis(Qo_est[0])
        Qi_ab_b = real_schur_torus_basis(Qi_est[0])
        Ro_ab = np.array([fit_abelian_torus_u1(Qo_est[k], Q_basis=Qo_ab_b) for k in range(n_ops)])
        Ri_ab = np.array([fit_abelian_torus_u1(Qi_est[k], Q_basis=Qi_ab_b) for k in range(n_ops)])
        ops_ab_fact = np.array([block_diag_orthogonal(Ro_ab[k], Ri_ab[k]) for k in range(n_ops)])

        fitted_ops = {
            "subspace_factored_orth_O16": ops_factored,
            "single_vec_contractive": ops_contractive,
            "unconstrained_ridge": ops_ridge,
            "commuting_abelian_norm": ops_abelian,
            "commuting_factored_SO2x4": ops_ab_fact,
        }

        E_out_test = E_out_all[16:]
        E_in_test = E_in_all[16:]

        for L in depths:
            n_eval = 80
            eval_cases = []
            for _ in range(n_eval):
                eo = int(rng.integers(0, 16))
                ei = int(rng.integers(0, 16))
                sops = [int(rng.integers(0, n_ops)) for _ in range(L)]
                # IDENTICAL inner-slot disturbance vector applied fairly to EVERY arm in matched regime!
                u_dist_seq = [np.concatenate([np.zeros(D_out), 0.15 * row_l2_normalize(rng.standard_normal((1, D_in)))[0]]) for _ in range(L)]
                h0 = np.concatenate([E_out_test[eo], E_in_test[ei]]) / math.sqrt(2.0)
                h_gt = h0.copy()
                R_gt_out = np.eye(D_out)
                R_gt_in = np.eye(D_in)
                for op in sops:
                    h_gt = h_gt @ M_true[op]
                    R_gt_out = R_gt_out @ Q_out_true[op]
                    R_gt_in = R_gt_in @ Q_in_true[op]
                eval_cases.append((eo, ei, sops, u_dist_seq, h0, h_gt, R_gt_out, R_gt_in))

            for arm in arms:
                ops_m = fitted_ops[arm]
                hits_m, errs_m, hits_c, errs_c = [], [], [], []
                for eo, ei, sops, u_dist_seq, h0, h_gt, R_gt_out, R_gt_in in eval_cases:
                    # Regime A: FAIR MATCHED DISTURBANCE (every arm receives IDENTICAL `u_dist_seq[step_i]`!)
                    hm = h0.copy()
                    for step_i, op in enumerate(sops):
                        if arm == "single_vec_contractive":
                            hm = 0.75 * (hm @ ops_m[op]) + u_dist_seq[step_i]
                            hm /= max(np.linalg.norm(hm), 1e-12)
                        elif arm == "unconstrained_ridge":
                            hm = hm @ ops_m[op] + u_dist_seq[step_i]
                        else:
                            hm = hm @ ops_m[op] + u_dist_seq[step_i]
                            hm /= max(np.linalg.norm(hm), 1e-12)
                    errs_m.append(float(np.linalg.norm(hm - h_gt)))
                    po_m = int(np.argmax((E_out_test @ R_gt_out) @ hm[:D_out]))
                    pi_m = int(np.argmax((E_in_test @ R_gt_in) @ hm[D_out:]))
                    hits_m.append(1.0 if (po_m == eo and pi_m == ei) else 0.0)
                    if arm == "unconstrained_ridge" and L == 8:
                        ridge_sv_stats["norm_L8"].append(float(np.linalg.norm(hm)))

                    # Regime B: ZERO-DISTURBANCE CLEAN ROLLOUT (explicit diagnostic comparison!)
                    hc = h0.copy()
                    for op in sops:
                        if arm == "single_vec_contractive":
                            hc = 0.75 * (hc @ ops_m[op])
                            hc /= max(np.linalg.norm(hc), 1e-12)
                        elif arm == "unconstrained_ridge":
                            hc = hc @ ops_m[op]
                        else:
                            hc = hc @ ops_m[op]
                            hc /= max(np.linalg.norm(hc), 1e-12)
                    errs_c.append(float(np.linalg.norm(hc - h_gt)))
                    po_c = int(np.argmax((E_out_test @ R_gt_out) @ hc[:D_out]))
                    pi_c = int(np.argmax((E_in_test @ R_gt_in) @ hc[D_out:]))
                    hits_c.append(1.0 if (po_c == eo and pi_c == ei) else 0.0)

                acc_matched[arm][L].append(float(np.mean(hits_m)))
                err_matched[arm][L].append(float(np.mean(errs_m)))
                acc_clean[arm][L].append(float(np.mean(hits_c)))
                err_clean[arm][L].append(float(np.mean(errs_c)))

    summary_matched = {}
    summary_clean = {}
    for arm in arms:
        summary_matched[arm] = {
            f"L{L}": {
                **{f"joint_acc_{k}": v for k, v in dist_stats(acc_matched[arm][L]).items()},
                "l2_err_mean": float(np.mean(err_matched[arm][L])),
                "per_seed_acc": acc_matched[arm][L],
                "per_seed_err": err_matched[arm][L],
            }
            for L in depths
        }
        summary_clean[arm] = {
            f"L{L}": {
                **{f"joint_acc_{k}": v for k, v in dist_stats(acc_clean[arm][L]).items()},
                "l2_err_mean": float(np.mean(err_clean[arm][L])),
            }
            for L in depths
        }
        lm_str = " | ".join(f"L={L}: {100*summary_matched[arm][f'L{L}']['joint_acc_mean']:5.1f}% (med={100*summary_matched[arm][f'L{L}']['joint_acc_median']:5.1f}%, err={summary_matched[arm][f'L{L}']['l2_err_mean']:.3f})" for L in [1, 4, 8])
        print(f"  [W3-b MATCHED {arm:27s}] {lm_str}", flush=True)
        print(f"  [W3-b CLEAN   {arm:27s}] L=8: {100*summary_clean[arm]['L8']['joint_acc_mean']:5.1f}% (err={summary_clean[arm]['L8']['l2_err_mean']:.3f})", flush=True)

    return {
        "n_seeds": len(seeds),
        "depths": depths,
        "protocol_notes": "Non-identity learned outer O(8) (+) inner O(8); identical inner-slot disturbance (norm 0.15) applied to ALL arms in primary matched regime; 3 deterministic train-loss restarts.",
        "ridge_singular_value_diagnostics": {
            "mean_max_sv": float(np.mean(ridge_sv_stats["max_sv"])),
            "mean_min_sv": float(np.mean(ridge_sv_stats["min_sv"])),
            "mean_state_norm_L8": float(np.mean(ridge_sv_stats["norm_L8"])),
        },
        "arms_matched_disturbance": summary_matched,
        "arms_zero_disturbance_diag": summary_clean,
        "_acc_L8": {a: np.array(acc_matched[a][8]) for a in arms},
        "_err_L8": {a: np.array(err_matched[a][8]) for a in arms},
    }


# =============================================================================
# PILLAR W4 — AFFINE MIDPOINT-CENTERED FIBER INVOLUTION (W4-a + 40 SYN & W4-b)
# =============================================================================


W4B_DOMAINS: Dict[str, List[Tuple[str, str]]] = {
    "size_scale": [
        ("large", "small"), ("big", "tiny"), ("huge", "minute"), ("giant", "dwarf"),
        ("tall", "short"), ("long", "brief"), ("wide", "narrow"), ("broad", "thin"),
        ("deep", "shallow"), ("thick", "slim"),
    ],
    "temperature_weather": [
        ("hot", "cold"), ("warm", "cool"), ("boiling", "freezing"), ("dry", "wet"),
        ("sunny", "cloudy"), ("mild", "harsh"), ("bright", "gloomy"), ("heat", "chill"),
        ("summer", "winter"), ("flame", "frost"),
    ],
    "speed_time": [
        ("fast", "slow"), ("quick", "gradual"), ("rapid", "sluggish"), ("swift", "steady"),
        ("early", "late"), ("young", "old"), ("new", "ancient"), ("modern", "antique"),
        ("fresh", "stale"), ("present", "past"),
    ],
    "quality_value": [
        ("good", "bad"), ("great", "poor"), ("best", "worst"), ("fine", "rough"),
        ("clean", "dirty"), ("pure", "foul"), ("rich", "broke"), ("wealthy", "needy"),
        ("cheap", "costly"), ("rare", "common"),
    ],
    "truth_logic": [
        ("true", "false"), ("right", "wrong"), ("real", "fake"), ("fact", "myth"),
        ("sure", "doubt"), ("clear", "vague"), ("plain", "obscure"), ("known", "hidden"),
        ("open", "secret"), ("public", "private"),
    ],
    "direction_space": [
        ("up", "down"), ("high", "low"), ("top", "bottom"), ("above", "below"),
        ("front", "back"), ("north", "south"), ("east", "west"), ("near", "far"),
        ("close", "distant"), ("inner", "outer"),
    ],
    "emotion_social": [
        ("happy", "sad"), ("joy", "grief"), ("love", "hate"), ("hope", "fear"),
        ("brave", "timid"), ("proud", "humble"), ("kind", "cruel"), ("gentle", "fierce"),
        ("friend", "enemy"), ("ally", "foe"),
    ],
    "light_sound_matter": [
        ("loud", "quiet"), ("noisy", "silent"), ("solid", "liquid"), ("full", "empty"),
        ("dense", "sparse"), ("tight", "loose"), ("stiff", "flexible"), ("alive", "dead"),
        ("awake", "asleep"), ("active", "idle"),
    ],
}

W4B_DOMAIN_FRAMES: Dict[str, List[str]] = {
    "size_scale": ["The building measured quite", "The gap looked very"],
    "temperature_weather": ["The afternoon weather felt", "The climate became"],
    "speed_time": ["The transit schedule seemed", "The era appeared"],
    "quality_value": ["The overall quality was", "The market price proved"],
    "truth_logic": ["The official statement sounded", "The underlying record remained"],
    "direction_space": ["The marker pointed toward the", "The ridge lay further"],
    "emotion_social": ["The speaker felt deeply", "The response stayed"],
    "light_sound_matter": ["The chamber remained completely", "The material felt"],
}


def run_pillar_w4(U64: np.ndarray, W64: np.ndarray, gpt2_tok: Any) -> Dict[str, Any]:
    print("\n=== [Pillar W4 R2] Wave 14 Thm 4 Affine Reflection (Verbatim Grids, +40 Syn, Matched Frames, Own-Midpoint Decomposition) ===", flush=True)
    inv_s2 = 1.0 / math.sqrt(2.0)
    Z64 = np.hstack([U64 * inv_s2, W64 * inv_s2])
    not_tid = gpt2_tok.encode(" not", add_special_tokens=False)[0]

    def _enc(w: str) -> int:
        tids = gpt2_tok.encode(" " + w, add_special_tokens=False)
        assert len(tids) == 1, f"Not single token: {w}"
        return tids[0]

    def _fit_origin_global(cal_p: np.ndarray, cal_n: np.ndarray, val_p: np.ndarray, val_n: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
        S_u = -(U64[cal_p].T @ U64[cal_n] + U64[cal_n].T @ U64[cal_p])
        ev_u, Q_u = np.linalg.eigh(0.5 * (S_u + S_u.T))
        Q_u = Q_u[:, np.argsort(ev_u)[::-1]]
        S_w = -(W64[cal_p].T @ W64[cal_n] + W64[cal_n].T @ W64[cal_p])
        ev_w, Q_w = np.linalg.eigh(0.5 * (S_w + S_w.T))
        Q_w = Q_w[:, np.argsort(ev_w)[::-1]]

        best_k, best_val = 1, -1e9
        best_Ru, best_Rw = np.eye(128), np.eye(128)
        for k in [1, 3, 5, 7, 11]:
            Ru = np.eye(128) - 2.0 * (Q_u[:, :k] @ Q_u[:, :k].T)
            Rw = np.eye(128) - 2.0 * (Q_w[:, :k] @ Q_w[:, :k].T)
            Zp = Z64[val_p]; Zn = Z64[val_n]
            Zp_r = np.hstack([(U64[val_p] @ Ru) * inv_s2, (W64[val_p] @ Rw) * inv_s2])
            Zn_r = np.hstack([(U64[val_n] @ Ru) * inv_s2, (W64[val_n] @ Rw) * inv_s2])
            sc = 0.5 * float(np.mean(np.sum(Zp_r * Zn, axis=1) - np.sum(Zp * Zn, axis=1)) + np.mean(np.sum(Zn_r * Zp, axis=1) - np.sum(Zn * Zp, axis=1)))
            if sc > best_val:
                best_val, best_k, best_Ru, best_Rw = sc, k, Ru, Rw
        return best_Ru, best_Rw, best_k

    def _eval_w4_suite(
        label: str,
        cal_pairs: List[Tuple[str, str]],
        val_pairs: List[Tuple[str, str]],
        test_pairs: List[Tuple[str, str]],
        neut_words: List[str],
        frames: List[str],
        syn_pairs: Optional[List[Tuple[str, str]]] = None,
        cal_doms: Optional[np.ndarray] = None,
        test_doms: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        # Verbatim PREREG:122 grids on BOTH W4-a and W4-b (P1-1)!
        k_grid = [1, 2, 4, 6, 8]
        r_grid = [1, 2, 4, 8]

        cal_w = {w for p in cal_pairs for w in p}
        val_w = {w for p in val_pairs for w in p}
        te_w = {w for p in test_pairs for w in p}
        assert cal_w.isdisjoint(val_w) and cal_w.isdisjoint(te_w) and val_w.isdisjoint(te_w)

        cal_p = np.array([_enc(a) for a, _ in cal_pairs], dtype=np.int64)
        cal_n = np.array([_enc(b) for _, b in cal_pairs], dtype=np.int64)
        val_p = np.array([_enc(a) for a, _ in val_pairs], dtype=np.int64)
        val_n = np.array([_enc(b) for _, b in val_pairs], dtype=np.int64)
        te_p = np.array([_enc(a) for a, _ in test_pairs], dtype=np.int64)
        te_n = np.array([_enc(b) for _, b in test_pairs], dtype=np.int64)
        nt_ids = np.array([_enc(w) for w in neut_words], dtype=np.int64)

        Ru_orig, Rw_orig, k_orig = _fit_origin_global(cal_p, cal_n, val_p, val_n)

        # Unsupervised cluster affine search on verbatim PREREG grid
        best_unsup_cfg = {"K": 1, "r": 1, "val_bidir": -1e9}
        unsup_mu = unsup_mw = None
        for K in k_grid:
            if K > len(cal_p):
                continue
            for r in r_grid:
                mu = fit_affine_domain_reflections(U64[cal_p], U64[cal_n], n_domains=K, rank=r, seed=14041)
                mw = fit_affine_domain_reflections(W64[cal_p], W64[cal_n], n_domains=K, rank=r, seed=14041)
                Up_v, d_vp = route_and_apply_affine_reflection(U64[val_p], mu, renormalize_sphere=True)
                Wp_v, _ = route_and_apply_affine_reflection(W64[val_p], mw, domain_override=d_vp, renormalize_sphere=True)
                Un_v, d_vn = route_and_apply_affine_reflection(U64[val_n], mu, renormalize_sphere=True)
                Wn_v, _ = route_and_apply_affine_reflection(W64[val_n], mw, domain_override=d_vn, renormalize_sphere=True)
                Zp, Zn = Z64[val_p], Z64[val_n]
                Zp_t = np.hstack([Up_v * inv_s2, Wp_v * inv_s2])
                Zn_t = np.hstack([Un_v * inv_s2, Wn_v * inv_s2])
                sc = 0.5 * float(np.mean(np.sum(Zp_t * Zn, axis=1) - np.sum(Zp * Zn, axis=1)) + np.mean(np.sum(Zn_t * Zp, axis=1) - np.sum(Zn * Zp, axis=1)))
                if sc > best_unsup_cfg["val_bidir"]:
                    best_unsup_cfg = {"K": K, "r": r, "val_bidir": sc}
                    unsup_mu, unsup_mw = mu, mw

        # Domain-labeled affine search (when cal_doms exist; test still routed UNSUPERVISED!)
        dom_mu = dom_mw = None
        best_dom_cfg = None
        if cal_doms is not None:
            best_dv, best_dr = -1e9, 1
            n_d = int(np.max(cal_doms) + 1)
            for r in r_grid:
                mu = fit_affine_domain_reflections(U64[cal_p], U64[cal_n], n_domains=n_d, rank=r, domain_labels=cal_doms)
                mw = fit_affine_domain_reflections(W64[cal_p], W64[cal_n], n_domains=n_d, rank=r, domain_labels=cal_doms)
                Up_v, d_vp = route_and_apply_affine_reflection(U64[val_p], mu, renormalize_sphere=True)
                Wp_v, _ = route_and_apply_affine_reflection(W64[val_p], mw, domain_override=d_vp, renormalize_sphere=True)
                Un_v, d_vn = route_and_apply_affine_reflection(U64[val_n], mu, renormalize_sphere=True)
                Wn_v, _ = route_and_apply_affine_reflection(W64[val_n], mw, domain_override=d_vn, renormalize_sphere=True)
                Zp, Zn = Z64[val_p], Z64[val_n]
                Zp_t = np.hstack([Up_v * inv_s2, Wp_v * inv_s2])
                Zn_t = np.hstack([Un_v * inv_s2, Wn_v * inv_s2])
                sc = 0.5 * float(np.mean(np.sum(Zp_t * Zn, axis=1) - np.sum(Zp * Zn, axis=1)) + np.mean(np.sum(Zn_t * Zp, axis=1) - np.sum(Zn * Zp, axis=1)))
                if sc > best_dv:
                    best_dv, best_dr, dom_mu, dom_mw = sc, r, mu, mw
            best_dom_cfg = {"K_labeled": n_d, "r": best_dr, "val_bidir": best_dv}

        hero_mu = dom_mu if dom_mu is not None else unsup_mu
        hero_mw = dom_mw if dom_mw is not None else unsup_mw
        hero_config_desc = f"domain_labeled(K={best_dom_cfg['K_labeled']}, r={best_dom_cfg['r']}, unsup_test_routing)" if dom_mu is not None else f"unsupervised(K={best_unsup_cfg['K']}, r={best_unsup_cfg['r']})"

        def _eval_arm(transform_u_w_fn, name_a: str) -> Dict[str, Any]:
            Up_1, Wp_1 = transform_u_w_fn(te_p, 1)
            Un_1, Wn_1 = transform_u_w_fn(te_n, 1)
            Up_2, Wp_2 = transform_u_w_fn(te_p, 2)
            Unt_1, Wnt_1 = transform_u_w_fn(nt_ids, 1)

            Zp, Zn, Znt = Z64[te_p], Z64[te_n], Z64[nt_ids]
            Zp_1 = np.hstack([row_l2_normalize(Up_1) * inv_s2, row_l2_normalize(Wp_1) * inv_s2])
            Zn_1 = np.hstack([row_l2_normalize(Un_1) * inv_s2, row_l2_normalize(Wn_1) * inv_s2])
            Znt_1 = np.hstack([row_l2_normalize(Unt_1) * inv_s2, row_l2_normalize(Wnt_1) * inv_s2])

            pair_word_bidir = 0.5 * ((np.sum(Zp_1 * Zn, axis=1) - np.sum(Zp * Zn, axis=1)) + (np.sum(Zn_1 * Zp, axis=1) - np.sum(Zn * Zp, axis=1)))
            inv_err = float(max(np.max(np.linalg.norm(Up_2 - U64[te_p], axis=1)), np.max(np.linalg.norm(Wp_2 - W64[te_p], axis=1))))

            # P1-7: Report BOTH (a) frame-contextualized word delta (delete-"not" scope) AND (b) literal "not"-token sentence delta!
            frame_ctx_bidir, literal_not_bidir = [], []
            for pi in range(len(te_p)):
                ftoks = gpt2_tok.encode(frames[pi % len(frames)], add_special_tokens=False)
                f_sum = np.sum(Z64[ftoks], axis=0)
                s_pos = row_l2_normalize((f_sum + Zp[pi])[None, :])[0]
                s_neg = row_l2_normalize((f_sum + Zn[pi])[None, :])[0]
                s_op_pos = row_l2_normalize((f_sum + Zp_1[pi])[None, :])[0]
                s_op_neg = row_l2_normalize((f_sum + Zn_1[pi])[None, :])[0]
                frame_ctx_bidir.append(0.5 * ((float(np.dot(s_op_pos, s_neg) - np.dot(s_pos, s_neg))) + (float(np.dot(s_op_neg, s_pos) - np.dot(s_neg, s_pos)))))
                # Literal "not" token baseline comparison: `s_op_pos` vs raw `frame + "not" + pos`
                s_lit_pos = row_l2_normalize((f_sum + Z64[not_tid] + Zp[pi])[None, :])[0]
                s_lit_neg = row_l2_normalize((f_sum + Z64[not_tid] + Zn[pi])[None, :])[0]
                literal_not_bidir.append(0.5 * ((float(np.dot(s_op_pos, s_neg) - np.dot(s_lit_pos, s_neg))) + (float(np.dot(s_op_neg, s_pos) - np.dot(s_lit_neg, s_pos)))))

            frame_ctx_arr = np.array(frame_ctx_bidir, dtype=np.float64)
            literal_not_arr = np.array(literal_not_bidir, dtype=np.float64)

            # Pool retrieval
            Z_pool = np.vstack([Zp, Zn])
            Q_pool = np.vstack([Zp_1, Zn_1])
            S_p = Q_pool @ Z_pool.T
            n_t = len(te_p)
            t1_p, mrr_p = [], []
            for i in range(2 * n_t):
                tgt = (i + n_t) % (2 * n_t)
                S_p[i, i] = -1e9
                rk = int(np.sum(S_p[i] > S_p[i, tgt]))
                t1_p.append(1.0 if rk == 0 else 0.0)
                mrr_p.append(1.0 / float(rk + 1))

            neut_ret = float(np.mean(np.sum(Znt_1 * Znt, axis=1)))
            pol_ret = float(0.5 * (np.mean(np.sum(Zp_1 * Zp, axis=1)) + np.mean(np.sum(Zn_1 * Zn, axis=1))))

            # Synonym preservation diagnostic (PREREG:122 `+40 syn`, P1-1!)
            syn_dcos = None
            if syn_pairs is not None:
                sa = np.array([_enc(a) for a, _ in syn_pairs], dtype=np.int64)
                sb = np.array([_enc(b) for _, b in syn_pairs], dtype=np.int64)
                Usa, Wsa = transform_u_w_fn(sa, 1)
                Zsa_1 = np.hstack([row_l2_normalize(Usa) * inv_s2, row_l2_normalize(Wsa) * inv_s2])
                syn_dcos = float(np.mean(np.sum(Zsa_1 * Z64[sb], axis=1) - np.sum(Z64[sa] * Z64[sb], axis=1)))

            rec = {
                "word_bidir_dcos": float(np.mean(pair_word_bidir)),
                "word_frac_pos_gt_1e12": float(np.mean(pair_word_bidir > 1e-12)),
                "frame_ctx_word_dcos": float(np.mean(frame_ctx_arr)),
                "literal_not_sent_gain_dcos": float(np.mean(literal_not_arr)),
                "syn_40_dcos": syn_dcos,
                "pool_top1": float(np.mean(t1_p)),
                "pool_mrr": float(np.mean(mrr_p)),
                "neutral_self_ret": neut_ret,
                "polar_self_ret": pol_ret,
                "neutral_minus_polar": float(neut_ret - pol_ret),
                "involution_max_err": inv_err,
            }
            print(f"  [{label} {name_a:26s}] word={rec['word_bidir_dcos']:+.5f} frame={rec['frame_ctx_word_dcos']:+.5f} lit_not={rec['literal_not_sent_gain_dcos']:+.5f} Top1={100*rec['pool_top1']:4.1f}% inv={inv_err:.1e}", flush=True)
            return {"summary": rec, "_word_pair": pair_word_bidir, "_frame_pair": frame_ctx_arr}

        def _aff_fn(mu, mw, use_oracle_dom=False):
            def _f(ids: np.ndarray, power: int):
                U_x, W_x = U64[ids].copy(), W64[ids].copy()
                if use_oracle_dom and test_doms is not None and len(ids) == len(test_doms):
                    dom_i = test_doms
                else:
                    dom_i = np.argmax(row_l2_normalize(U_x) @ mu["routing_centroids"].T, axis=1).astype(np.int32)
                for _ in range(power):
                    U_x, _ = route_and_apply_affine_reflection(U_x, mu, domain_override=dom_i, renormalize_sphere=False)
                    W_x, _ = route_and_apply_affine_reflection(W_x, mw, domain_override=dom_i, renormalize_sphere=False)
                return U_x, W_x
            return _f

        def _orig_fn(ids: np.ndarray, power: int):
            U_x, W_x = U64[ids].copy(), W64[ids].copy()
            for _ in range(power):
                U_x = U_x @ Ru_orig
                W_x = W_x @ Rw_orig
            return U_x, W_x

        def _id_fn(ids: np.ndarray, power: int):
            return U64[ids].copy(), W64[ids].copy()

        # Matched-rank 20-draw random affine reflection (same midpoints as hero, random rank-r projectors!)
        rng_r = np.random.default_rng(14045)
        rand_word_acc = np.zeros(len(te_p), dtype=np.float64)
        rand_frame_acc = np.zeros(len(te_p), dtype=np.float64)
        n_draws = 20
        for _ in range(n_draws):
            rmu = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in hero_mu.items()}
            rmw = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in hero_mw.items()}
            for ci_d in range(rmu["n_domains"]):
                rk_d = int(rmu["effective_ranks"][ci_d])
                Qu, _ = np.linalg.qr(rng_r.standard_normal((128, rk_d)))
                Qw, _ = np.linalg.qr(rng_r.standard_normal((128, rk_d)))
                rmu["projectors"][ci_d] = Qu @ Qu.T
                rmw["projectors"][ci_d] = Qw @ Qw.T
            Up_1, Wp_1 = _aff_fn(rmu, rmw)(te_p, 1)
            Un_1, Wn_1 = _aff_fn(rmu, rmw)(te_n, 1)
            Zp, Zn = Z64[te_p], Z64[te_n]
            Zp_1 = np.hstack([row_l2_normalize(Up_1) * inv_s2, row_l2_normalize(Wp_1) * inv_s2])
            Zn_1 = np.hstack([row_l2_normalize(Un_1) * inv_s2, row_l2_normalize(Wn_1) * inv_s2])
            rand_word_acc += 0.5 * ((np.sum(Zp_1 * Zn, axis=1) - np.sum(Zp * Zn, axis=1)) + (np.sum(Zn_1 * Zp, axis=1) - np.sum(Zn * Zp, axis=1))) / n_draws
            for pi in range(len(te_p)):
                ftoks = gpt2_tok.encode(frames[pi % len(frames)], add_special_tokens=False)
                f_sum = np.sum(Z64[ftoks], axis=0)
                s_pos = row_l2_normalize((f_sum + Zp[pi])[None, :])[0]
                s_neg = row_l2_normalize((f_sum + Zn[pi])[None, :])[0]
                s_np = row_l2_normalize((f_sum + Zp_1[pi])[None, :])[0]
                s_nn = row_l2_normalize((f_sum + Zn_1[pi])[None, :])[0]
                rand_frame_acc[pi] += 0.5 * ((float(np.dot(s_np, s_neg) - np.dot(s_pos, s_neg))) + (float(np.dot(s_nn, s_pos) - np.dot(s_neg, s_pos)))) / n_draws

        # R2-P1-3 Decomposition Diagnostic: Exact pair-own midpoint m_new with matched independent
        # unsupervised routing, oracle routing (W4-b), unsup K=1 routing (W4-b), AND 100-draw random-P floor!
        def _own_mid_pair_dcos(mu_m: Dict[str, Any], mw_m: Dict[str, Any], dom_p_arr: np.ndarray, dom_n_arr: np.ndarray) -> np.ndarray:
            vals = np.empty(len(te_p), dtype=np.float64)
            for pi in range(len(te_p)):
                cp_i = int(dom_p_arr[pi])
                cn_i = int(dom_n_arr[pi])
                mu_own = 0.5 * (U64[te_p[pi]] + U64[te_n[pi]])
                mw_own = 0.5 * (W64[te_p[pi]] + W64[te_n[pi]])
                up_own = apply_affine_reflection(U64[te_p[pi]], mu_own, mu_m["projectors"][cp_i])
                wp_own = apply_affine_reflection(W64[te_p[pi]], mw_own, mw_m["projectors"][cp_i])
                un_own = apply_affine_reflection(U64[te_n[pi]], mu_own, mu_m["projectors"][cn_i])
                wn_own = apply_affine_reflection(W64[te_n[pi]], mw_own, mw_m["projectors"][cn_i])
                zp_o = np.concatenate([up_own / np.linalg.norm(up_own) * inv_s2, wp_own / np.linalg.norm(wp_own) * inv_s2])
                zn_o = np.concatenate([un_own / np.linalg.norm(un_own) * inv_s2, wn_own / np.linalg.norm(wn_own) * inv_s2])
                vals[pi] = 0.5 * (
                    (float(np.dot(zp_o, Z64[te_n[pi]]) - np.dot(Z64[te_p[pi]], Z64[te_n[pi]])))
                    + (float(np.dot(zn_o, Z64[te_p[pi]]) - np.dot(Z64[te_n[pi]], Z64[te_p[pi]])))
                )
            return vals

        dom_unsup_p = np.argmax(row_l2_normalize(U64[te_p]) @ hero_mu["routing_centroids"].T, axis=1)
        dom_unsup_n = np.argmax(row_l2_normalize(U64[te_n]) @ hero_mu["routing_centroids"].T, axis=1)
        own_mid_unsup_indep = _own_mid_pair_dcos(hero_mu, hero_mw, dom_unsup_p, dom_unsup_n)
        own_mid_unsup_shared_p = _own_mid_pair_dcos(hero_mu, hero_mw, dom_unsup_p, dom_unsup_p)
        own_mid_oracle = _own_mid_pair_dcos(hero_mu, hero_mw, test_doms, test_doms) if test_doms is not None else None
        if dom_mu is not None:
            dom_u1_p = np.argmax(row_l2_normalize(U64[te_p]) @ unsup_mu["routing_centroids"].T, axis=1)
            dom_u1_n = np.argmax(row_l2_normalize(U64[te_n]) @ unsup_mu["routing_centroids"].T, axis=1)
            own_mid_unsup_k1 = _own_mid_pair_dcos(unsup_mu, unsup_mw, dom_u1_p, dom_u1_n)
        else:
            own_mid_unsup_k1 = None

        # 100-draw random rank-matched orthogonal projector floor at the exact same own midpoint m_new!
        rng_om = np.random.default_rng(14048 if test_doms is None else 14049)
        n_om_draws = 100
        own_mid_rand_acc = np.zeros(len(te_p), dtype=np.float64)
        for _ in range(n_om_draws):
            rmu_o = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in hero_mu.items()}
            rmw_o = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in hero_mw.items()}
            for ci_d in range(rmu_o["n_domains"]):
                rk_d = int(rmu_o["effective_ranks"][ci_d])
                Qu, _ = np.linalg.qr(rng_om.standard_normal((128, rk_d)))
                Qw, _ = np.linalg.qr(rng_om.standard_normal((128, rk_d)))
                rmu_o["projectors"][ci_d] = Qu @ Qu.T
                rmw_o["projectors"][ci_d] = Qw @ Qw.T
            own_mid_rand_acc += _own_mid_pair_dcos(rmu_o, rmw_o, dom_unsup_p, dom_unsup_n) / n_om_draws

        own_mid_diag: Dict[str, Any] = {
            "own_midpoint_learned_P_unsup_indep_mean": float(np.mean(own_mid_unsup_indep)),
            "own_midpoint_learned_P_unsup_shared_p_mean": float(np.mean(own_mid_unsup_shared_p)),
            "own_midpoint_random_P_100draws_mean": float(np.mean(own_mid_rand_acc)),
            "excess_unsup_indep_vs_random_P": paired_bootstrap_ci_p(own_mid_unsup_indep - own_mid_rand_acc, seed=14051),
            "excess_unsup_shared_p_vs_random_P": paired_bootstrap_ci_p(own_mid_unsup_shared_p - own_mid_rand_acc, seed=14052),
        }
        if own_mid_oracle is not None:
            own_mid_diag["own_midpoint_learned_P_oracle_mean"] = float(np.mean(own_mid_oracle))
            own_mid_diag["excess_oracle_vs_random_P"] = paired_bootstrap_ci_p(own_mid_oracle - own_mid_rand_acc, seed=14053)
        if own_mid_unsup_k1 is not None:
            own_mid_diag["own_midpoint_learned_P_unsup_K1_mean"] = float(np.mean(own_mid_unsup_k1))
            own_mid_diag["excess_unsup_K1_vs_random_P"] = paired_bootstrap_ci_p(own_mid_unsup_k1 - own_mid_rand_acc, seed=14054)

        arms_out = {
            "affine_domain_fiber": _eval_arm(_aff_fn(hero_mu, hero_mw, use_oracle_dom=False), "affine_domain_fiber"),
            "origin_R_not_global": _eval_arm(_orig_fn, "origin_R_not_global"),
            "delete_only_R_eq_I": _eval_arm(_id_fn, "delete_only_R_eq_I"),
            "random_affine_matched": {
                "summary": {"word_bidir_dcos": float(np.mean(rand_word_acc)), "frame_ctx_word_dcos": float(np.mean(rand_frame_acc))},
                "_word_pair": rand_word_acc,
                "_frame_pair": rand_frame_acc,
            },
        }
        if dom_mu is not None:
            # P1-6 FIX: Explicitly evaluate and report unsupervised K,r model alongside K=8 domain-labeled model!
            arms_out["affine_unsup_cluster_diag"] = _eval_arm(_aff_fn(unsup_mu, unsup_mw, use_oracle_dom=False), "affine_unsup_cluster")
            arms_out["affine_domain_oracle_diag"] = _eval_arm(_aff_fn(hero_mu, hero_mw, use_oracle_dom=True), "affine_oracle_diag")
            routing_acc = float(0.5 * (np.mean(dom_unsup_p == test_doms) + np.mean(dom_unsup_n == test_doms)))
        else:
            routing_acc = None

        print(
            f"  [{label} own_midpoint diag ] unsup_indep={own_mid_diag['own_midpoint_learned_P_unsup_indep_mean']:+.5f}, "
            f"oracle={own_mid_diag.get('own_midpoint_learned_P_oracle_mean', float('nan')):+.5f}, "
            f"rand_P(100)={own_mid_diag['own_midpoint_random_P_100draws_mean']:+.5f}, "
            f"excess_p={own_mid_diag['excess_unsup_indep_vs_random_P']['p_raw']:.4g}",
            flush=True,
        )
        return {
            "hero_config_executed": hero_config_desc,
            "val_selected_unsup_cfg": best_unsup_cfg,
            "val_selected_dom_cfg": best_dom_cfg,
            "origin_global_k_val": k_orig,
            "unsupervised_domain_routing_acc": routing_acc,
            "own_midpoint_decomposition_diag": own_mid_diag,
            "arms": {k: v["summary"] for k, v in arms_out.items()},
            "_arms_raw": arms_out,
        }

    b3 = build_b3_antonym_splits()
    b3_test_pairs = [(d["pos"], d["ant"]) for d in b3["test_40"]]
    b3_frames = [d["prefix"] for d in b3["test_40"]]
    b3_syn_pairs = [(d["pos"], d["syn"]) for d in b3["test_40"]]

    w4a = _eval_w4_suite(
        "W4-a CrossDom",
        cal_pairs=b3["cal_60"],
        val_pairs=b3["val_20"],
        test_pairs=b3_test_pairs,
        neut_words=b3["neutral_nouns_40"],
        frames=b3_frames,
        syn_pairs=b3_syn_pairs,
    )

    cal_b, val_b, te_b = [], [], []
    cal_d, te_d, te_frames = [], [], []
    for di, (dname, plist) in enumerate(W4B_DOMAINS.items()):
        cal_b.extend(plist[:6]); cal_d.extend([di] * 6)
        val_b.extend(plist[6:8])
        te_b.extend(plist[8:10]); te_d.extend([di] * 2)
        te_frames.extend(W4B_DOMAIN_FRAMES[dname])

    w4b = _eval_w4_suite(
        "W4-b 8-Domain",
        cal_pairs=cal_b,
        val_pairs=val_b,
        test_pairs=te_b,
        neut_words=b3["neutral_nouns_40"],
        frames=te_frames,  # P1-7 FIX: Matched domain frames!
        cal_doms=np.array(cal_d, dtype=np.int32),
        test_doms=np.array(te_d, dtype=np.int32),
    )

    # Family W4 Holm-5 (includes BOTH `delete_only_R_eq_I` AND `random_affine_matched` per PREREG:129!)
    c_w4 = [
        ("H-W4.1_w4a_word_affine_vs_origin", paired_bootstrap_ci_p(w4a["_arms_raw"]["affine_domain_fiber"]["_word_pair"] - w4a["_arms_raw"]["origin_R_not_global"]["_word_pair"], seed=14041)),
        ("H-W4.2_w4a_frame_affine_vs_delete_I", paired_bootstrap_ci_p(w4a["_arms_raw"]["affine_domain_fiber"]["_frame_pair"] - w4a["_arms_raw"]["delete_only_R_eq_I"]["_frame_pair"], seed=14042)),
        ("H-W4.3_w4b_word_affine_vs_origin", paired_bootstrap_ci_p(w4b["_arms_raw"]["affine_domain_fiber"]["_word_pair"] - w4b["_arms_raw"]["origin_R_not_global"]["_word_pair"], seed=14043)),
        ("H-W4.4a_w4b_frame_affine_vs_delete_I", paired_bootstrap_ci_p(w4b["_arms_raw"]["affine_domain_fiber"]["_frame_pair"] - w4b["_arms_raw"]["delete_only_R_eq_I"]["_frame_pair"], seed=14044)),
        ("H-W4.4b_w4b_frame_affine_vs_random", paired_bootstrap_ci_p(w4b["_arms_raw"]["affine_domain_fiber"]["_frame_pair"] - w4b["_arms_raw"]["random_affine_matched"]["_frame_pair"], seed=14045)),
    ]
    p_w4_adj = holm_adjust([c[1]["p_raw"] for c in c_w4])
    for (cname, crec), padj in zip(c_w4, p_w4_adj):
        crec["p_holm5"] = float(padj)
        crec["pass"] = bool(padj < 0.05 and crec["mean_diff"] > 0.0)
        print(f"  {cname:38s}: diff={crec['mean_diff']:+.5f} [{crec['ci95_lo']:+.5f}, {crec['ci95_hi']:+.5f}], p_holm5={padj:.4f} -> {'PASS' if crec['pass'] else 'NULL/NEG'}", flush=True)

    return {
        "w4a_cross_domain": {k: v for k, v in w4a.items() if k != "_arms_raw"},
        "w4b_within_8domain": {k: v for k, v in w4b.items() if k != "_arms_raw"},
        "contrasts_holm5": {k: v for k, v in c_w4},
    }


# =============================================================================
# PILLAR W5 — STATEFUL COMPETING-BASIN 5-STEP TRAJECTORIES + EXACT SU(2) RK4
# =============================================================================


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact Hamilton quaternion product in R^4 ~= SU(2)."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _qconj(a: np.ndarray) -> np.ndarray:
    return np.array([a[0], -a[1], -a[2], -a[3]], dtype=np.float64)


def _bridge_lohe_su2_rhs(q: np.ndarray, qp: np.ndarray, qe: np.ndarray, alpha: float) -> np.ndarray:
    """Exact BridgeLohe.loheRHS quaternion tangent flow on S^3 ~= SU(2): X - q * (q* X) = X - <X,q> q (symmetric real part)."""
    X = float(np.dot(q, qp)) * qp - float(alpha) * float(np.dot(q, qe)) * qe
    # Quaternion Lohe formula on unit S^3: dq/dt = (1/2) * (X - q * (X* * q)) = X - <X, q> q!
    # Compute explicitly via Hamilton product to verify identity to machine precision!
    return 0.5 * (X - _qmul(q, _qmul(_qconj(X), q)))


def run_pillar_w5(U64: np.ndarray) -> Dict[str, Any]:
    print("\n=== [Pillar W5 R3] Exact-Alpha Stateful 5-Step Basin Verification (Real 50K S^127) + Exact SU(2) RK4 BridgeLohe ===", flush=True)
    # 1. Exact S^3 ~= SU(2) BridgeLohe quaternion ODE integration + energy + slope + Hessian curvature (P2-19, R2-P2-4)!
    rng_su2 = np.random.default_rng(14050)
    max_energy_err = 0.0
    max_slope_err = 0.0
    max_bias_err = 0.0
    max_curv_fd_err = 0.0
    max_curv_dir_err = 0.0
    max_ode_rhs_err = 0.0
    for _ in range(40):
        c = float(rng_su2.uniform(0.45, 0.85))
        s = math.sqrt(1.0 - c * c)
        alpha = float(rng_su2.uniform(c * c + 0.05, min(2.0, 1.0 / (c * c) - 0.05)))
        qp = np.array([1.0, 0.0, 0.0, 0.0])
        qe = np.array([c, s, 0.0, 0.0])
        gap_num = float(contrastive_basin_energy(qe, qp, qe, alpha) - contrastive_basin_energy(qp, qp, qe, alpha))
        max_energy_err = max(max_energy_err, abs(gap_num - 0.5 * (1.0 + alpha) * (1.0 - c * c)))

        th0 = math.acos(c)
        th = 0.5 * th0
        u_perp = np.array([s, -c, 0.0, 0.0])
        z_th = math.cos(th) * qe + math.sin(th) * u_perp
        dz_th = -math.sin(th) * qe + math.cos(th) * u_perp
        F_quat = _bridge_lohe_su2_rhs(z_th, qp, qe, alpha)
        F_sph = contrastive_spherical_gradient_force(z_th, qp, qe, alpha)
        max_ode_rhs_err = max(max_ode_rhs_err, float(np.linalg.norm(F_quat - F_sph)))
        slope_th = -math.cos(th0 - th) * math.sin(th0 - th) - alpha * math.cos(th) * math.sin(th)
        max_slope_err = max(max_slope_err, abs(-float(np.dot(F_quat, dz_th)) - slope_th))

        F_pos = _bridge_lohe_su2_rhs(qp, qp, qe, alpha)
        max_bias_err = max(max_bias_err, abs(float(np.dot(F_pos, np.array([0.0, -1.0, 0.0, 0.0]))) - alpha * c * s))

        # Exact transverse Hessian curvature at z_err along orthonormal w_t = [0,0,1,0]:
        # E_alpha(cos(t) qe + sin(t) w_t) = -0.5 c^2 cos^2(t) + 0.5 alpha cos^2(t) -> d^2 E / dt^2|_{t=0} = -(alpha - c^2)
        h_fd = 1e-4
        w_t = np.array([0.0, 0.0, 1.0, 0.0])
        e_p = float(contrastive_basin_energy(math.cos(h_fd) * qe + math.sin(h_fd) * w_t, qp, qe, alpha))
        e_0 = float(contrastive_basin_energy(qe, qp, qe, alpha))
        e_m = float(contrastive_basin_energy(math.cos(-h_fd) * qe + math.sin(-h_fd) * w_t, qp, qe, alpha))
        curv_fd = (e_p - 2.0 * e_0 + e_m) / (h_fd * h_fd)
        curv_exact_dir = -float(np.dot(_bridge_lohe_su2_rhs(math.cos(1e-5) * qe + math.sin(1e-5) * w_t, qp, qe, alpha), w_t)) / math.sin(1e-5)
        curv_target = -(alpha - c * c)
        max_curv_fd_err = max(max_curv_fd_err, abs(curv_fd - curv_target))
        max_curv_dir_err = max(max_curv_dir_err, abs(curv_exact_dir - curv_target))

    # Also integrate 1 live RK4 trajectory on S^3 ~= SU(2) and verify exact unit-norm preservation & energy descent!
    q_rk = row_l2_normalize((np.array([0.6, 0.8, 0.0, 0.0]) + 0.05 * np.array([0.0, 0.0, 1.0, 0.0]))[None, :])[0]
    qp0 = np.array([1.0, 0.0, 0.0, 0.0]); qe0 = np.array([0.6, 0.8, 0.0, 0.0])
    dt = 0.05
    for _ in range(120):
        k1 = _bridge_lohe_su2_rhs(q_rk, qp0, qe0, 1.0)
        k2 = _bridge_lohe_su2_rhs(q_rk + 0.5 * dt * k1, qp0, qe0, 1.0)
        k3 = _bridge_lohe_su2_rhs(q_rk + 0.5 * dt * k2, qp0, qe0, 1.0)
        k4 = _bridge_lohe_su2_rhs(q_rk + dt * k3, qp0, qe0, 1.0)
        q_rk = q_rk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    rk4_norm_drift = abs(float(np.linalg.norm(q_rk)) - 1.0)
    rk4_final_cos_pos = float(np.dot(q_rk / np.linalg.norm(q_rk), qp0))

    su2_max_err = max(max_energy_err, max_slope_err, max_bias_err, max_ode_rhs_err)
    print(f"  [W5 S^3 ~= SU(2) BridgeLohe] exact_err={su2_max_err:.3e}, curv_fd_err={max_curv_fd_err:.3e}, curv_dir_err={max_curv_dir_err:.3e}, RK4_norm_drift={rk4_norm_drift:.3e}, RK4_cos_pos={rk4_final_cos_pos:.4f}", flush=True)

    # 2. Real 50K S^127 high-overlap pairs c in [0.45, 0.85]
    active_ids = np.flatnonzero(np.linalg.norm(U64, axis=1) > 1e-12)
    rng_pool = np.random.default_rng(14051)
    pool_ids = rng_pool.choice(active_ids, size=4000, replace=False)
    U_pool = row_l2_normalize(U64[pool_ids])
    S_pool = U_pool @ U_pool.T
    np.fill_diagonal(S_pool, -1.0)
    real_pairs: List[Tuple[int, int, float]] = []
    for i in range(len(pool_ids)):
        cands = np.flatnonzero((S_pool[i] >= 0.45) & (S_pool[i] <= 0.85))
        if len(cands) > 0:
            j = int(cands[int(rng_pool.integers(0, len(cands)))])
            real_pairs.append((i, j, float(S_pool[i, j])))
    assert len(real_pairs) >= 1000

    def _orthonormal_trans(rng: np.random.Generator, zp: np.ndarray, ze: np.ndarray) -> np.ndarray:
        """Exact Gram-Schmidt orthogonal to span{zp, ze} (P2-3 FIX!)."""
        c = float(np.dot(zp, ze))
        e1 = zp
        e2 = ze - c * zp
        e2 = e2 / max(float(np.linalg.norm(e2)), 1e-12)
        w = rng.standard_normal(len(zp))
        w = w - float(np.dot(w, e1)) * e1 - float(np.dot(w, e2)) * e2
        return w / max(float(np.linalg.norm(w)), 1e-12)

    def _householder_transport(u_from: np.ndarray, u_to: np.ndarray) -> np.ndarray:
        """Exact minimal O(128) Householder orthogonal reflection (det = -1) mapping unit u_from -> u_to."""
        s_vec = u_from + u_to
        sn = float(np.linalg.norm(s_vec))
        if sn < 1e-12:
            return -np.eye(len(u_from))
        v = s_vec / sn
        return 2.0 * np.outer(v, v) - np.eye(len(u_from))

    def _alpha_exact_for_mode(alpha_mode: str, c_val: float, gold_frac: float) -> float:
        """Exact literal Wave 14 Thm 5 coupling parameter alpha (R2-P1-1 FIX: zero hidden shift!)."""
        if alpha_mode == "uncurated_alpha_neg1":
            return -1.0
        elif alpha_mode == "positive_only_alpha_0":
            return 0.0
        elif alpha_mode == "sub_window":
            return float(0.5 * (c_val ** 2))
        elif alpha_mode == "goldilocks_val":
            return float((c_val ** 2) + gold_frac * ((1.0 / (c_val ** 2)) - (c_val ** 2)))
        else:  # over_window: alpha = 1/c^2 + 1.0
            return float((1.0 / (c_val ** 2)) + 1.0)

    def _eval_seed(sd: int, alpha_mode: str, gold_frac: float = 0.25) -> Dict[str, float]:
        rng = np.random.default_rng(sd)
        n_traj = 60
        n_steps_sym = 5
        chained_5step_ok = []
        empirical_escape_ok = []
        final_cos_pos = []

        for _ in range(n_traj):
            # Pick a 5-step sequence of real 50K semantic neighborhoods
            step_pairs = [real_pairs[int(rng.integers(0, len(real_pairs)))] for _ in range(n_steps_sym)]
            # Initialize step 0 state with random near-confounder perturbation (genuine stochastic initial state)
            i0, j0, c0 = step_pairs[0]
            zp_prev = U_pool[i0]
            ze0 = U_pool[j0]
            w0 = _orthonormal_trans(rng, zp_prev, ze0)
            mix_err = float(rng.uniform(0.65, 0.90))
            z_cur = row_l2_normalize((mix_err * ze0 + (1.0 - mix_err) * zp_prev + 0.30 * w0)[None, :])[0]

            all_5_ok = True
            for step_i in range(n_steps_sym):
                ip, je, c_val = step_pairs[step_i]
                zp = U_pool[ip]
                ze = U_pool[je]
                if step_i > 0:
                    # GENUINE STATEFUL CHAINING: transport previous step's actual relaxed output `z_cur`
                    # from previous waypoint `zp_prev` toward next neighborhood with stochastic confounder drift!
                    R_step = _householder_transport(zp_prev, zp)
                    z_trans = z_cur @ R_step
                    w_t = _orthonormal_trans(rng, zp, ze)
                    drift_e = float(rng.uniform(0.30, 0.70))
                    z_in = row_l2_normalize(((1.0 - drift_e) * z_trans + drift_e * ze + 0.22 * w_t)[None, :])[0]
                else:
                    z_in = z_cur

                a_eff = _alpha_exact_for_mode(alpha_mode, c_val, gold_frac)
                rel = contrastive_spherical_relaxation(z_in, zp, ze, alpha=a_eff, step_size=0.16, n_steps=35)
                z_cur = rel["z_final"]
                cp = float(np.dot(z_cur, zp))
                ce = float(np.dot(z_cur, ze))
                if cp <= ce + 0.02:
                    all_5_ok = False
                if step_i == 0:
                    empirical_escape_ok.append(1.0 if cp > ce + 0.02 else 0.0)
                final_cos_pos.append(cp)
                zp_prev = zp

            chained_5step_ok.append(1.0 if all_5_ok else 0.0)

        return {
            "chained_5step_acc": float(np.mean(chained_5step_ok)),
            "empirical_escape_rate": float(np.mean(empirical_escape_ok)),
            "final_cos_pos": float(np.mean(final_cos_pos)),
        }

    # Strictly val-calibrate gold_frac in {0.10, 0.25, 0.50, 0.75} (inside exact (c^2, 1/c^2)) on val seeds 63901..63905
    val_seeds = list(range(63901, 63906))
    gf_grid = [0.10, 0.25, 0.50, 0.75]
    best_gf, best_val_score = 0.25, -1e9
    gf_sweep = {}
    for gf in gf_grid:
        v_recs = [_eval_seed(sd, "goldilocks_val", gold_frac=gf) for sd in val_seeds]
        sc = float(np.mean([r["chained_5step_acc"] + 0.5 * r["final_cos_pos"] for r in v_recs]))
        gf_sweep[str(gf)] = {
            "val_chained_5step_acc": float(np.mean([r["chained_5step_acc"] for r in v_recs])),
            "val_escape_rate": float(np.mean([r["empirical_escape_rate"] for r in v_recs])),
            "val_cos_pos": float(np.mean([r["final_cos_pos"] for r in v_recs])),
            "val_score": sc,
        }
        if sc > best_val_score:
            best_val_score, best_gf = sc, gf
    print(f"  [W5 R3 val] Locked gold_frac={best_gf} (sweep={gf_sweep})", flush=True)

    test_seeds = list(range(64001, 64021))
    regimes = ["uncurated_alpha_neg1", "positive_only_alpha_0", "sub_window", "goldilocks_val", "over_window"]
    per_reg = {rg: {"acc": [], "esc": [], "cos_pos": []} for rg in regimes}
    for rg in regimes:
        for sd in test_seeds:
            r = _eval_seed(sd, rg, gold_frac=best_gf)
            per_reg[rg]["acc"].append(r["chained_5step_acc"])
            per_reg[rg]["esc"].append(r["empirical_escape_rate"])
            per_reg[rg]["cos_pos"].append(r["final_cos_pos"])
        print(
            f"  [W5 R3 TEST {rg:22s}] chained_5step={100*np.mean(per_reg[rg]['acc']):5.1f}% (std={100*np.std(per_reg[rg]['acc'], ddof=1):4.1f}%) | "
            f"emp_escape={100*np.mean(per_reg[rg]['esc']):5.1f}% | cos(z_fin,z+)={np.mean(per_reg[rg]['cos_pos']):.4f}",
            flush=True,
        )

    c_w5 = [
        ("H-W5.1_pos_only_vs_uncurated_chained_acc", paired_wilcoxon_20(np.array(per_reg["positive_only_alpha_0"]["acc"]), np.array(per_reg["uncurated_alpha_neg1"]["acc"]))),
        ("H-W5.2_goldilocks_vs_pos_only_chained_acc", paired_wilcoxon_20(np.array(per_reg["goldilocks_val"]["acc"]), np.array(per_reg["positive_only_alpha_0"]["acc"]))),
        ("H-W5.3_goldilocks_vs_over_cos_pos", paired_wilcoxon_20(np.array(per_reg["goldilocks_val"]["cos_pos"]), np.array(per_reg["over_window"]["cos_pos"]))),
        ("H-W5.4_su2_bridge_lohe_exact_lt_1e13", {"max_err": su2_max_err, "max_curv_fd_err": max_curv_fd_err, "max_curv_dir_err": max_curv_dir_err, "rk4_norm_drift": rk4_norm_drift, "rk4_final_cos_pos": rk4_final_cos_pos, "pass_exact": bool(su2_max_err < 1e-13), "p_raw": None}),
    ]
    p_w5_adj = holm_adjust([c[1]["p_raw"] for c in c_w5[:3]])
    for (cname, crec), padj in zip(c_w5[:3], p_w5_adj):
        crec["p_holm3"] = float(padj)
        crec["pass"] = bool(padj < 0.05 and crec["mean_gain"] > 0.0)
        print(f"  {cname:42s}: gain={crec['mean_gain']:+.5f} ({crec['wins']}/{crec['ties']}/{crec['losses']}), p_holm3={padj:.3e} -> {'PASS' if crec['pass'] else 'NULL'}", flush=True)
    c_w5[3][1]["pass"] = c_w5[3][1]["pass_exact"]
    print(f"  H-W5.4_su2_bridge_lohe_exact_lt_1e13      : max_err={su2_max_err:.3e} -> {'PASS' if c_w5[3][1]['pass'] else 'FAIL'}", flush=True)

    return {
        "protocol_notes": "Stateful chained 5-step trajectories with exact literal coupling parameter alpha in {-1.0, 0.0, 0.5 c^2, c^2 + gf*(1/c^2 - c^2), 1/c^2 + 1.0} (R2-P1-1 fix: zero hidden shift), transported via minimal O(128) Householder reflection (det=-1). Classified as deterministic/analytic basin verification separate from stochastic empirical tests.",
        "exact_alpha_parameterization": True,
        "su2_bridge_lohe_audit": {
            "max_energy_err": max_energy_err,
            "max_slope_err": max_slope_err,
            "max_target_bias_err": max_bias_err,
            "max_quaternion_vs_sphere_rhs_err": max_ode_rhs_err,
            "max_hessian_curv_fd_err": max_curv_fd_err,
            "max_hessian_curv_dir_err": max_curv_dir_err,
            "rk4_norm_drift": rk4_norm_drift,
            "rk4_final_cos_pos": rk4_final_cos_pos,
            "max_err": su2_max_err,
        },
        "n_real_50k_high_overlap_pairs": len(real_pairs),
        "val_gold_frac_locked": best_gf,
        "val_gold_frac_sweep": gf_sweep,
        "regimes": {
            rg: {
                "chained_5step_acc_mean": float(np.mean(per_reg[rg]["acc"])),
                "chained_5step_acc_std": float(np.std(per_reg[rg]["acc"], ddof=1)),
                "empirical_escape_rate_mean": float(np.mean(per_reg[rg]["esc"])),
                "final_cos_pos_mean": float(np.mean(per_reg[rg]["cos_pos"])),
                "per_seed_acc": per_reg[rg]["acc"],
                "per_seed_esc": per_reg[rg]["esc"],
                "per_seed_cos_pos": per_reg[rg]["cos_pos"],
            }
            for rg in regimes
        },
        "contrasts_holm3_plus_exact": {k: v for k, v in c_w5},
    }


def main() -> None:
    t0 = time.perf_counter()
    code_git_wayfaring = git_rev_parse(WAYFARING_ROOT, "HEAD")
    code_git_platonic = git_rev_parse(PLATONIC_ROOT, "HEAD")
    prereg_r1_commit = git_rev_parse(WAYFARING_ROOT, "7c2a7579b4be3944d589cb03d69e4d21e173d50d")
    print(f"[Wave 14 W3/W4/W5 R3] Strictly CPU float64 starting (UTC {datetime.now(timezone.utc).isoformat()})", flush=True)
    print(f"  Git anchors: wayfaring={code_git_wayfaring[:12]}, platonic={code_git_platonic[:12]}, prereg_r1={prereg_r1_commit[:12]}", flush=True)

    atlas_path = CACHE_DIR / "cc_dirjw_p05_80st_s911.npz"
    atlas = np.load(atlas_path)
    U64 = row_l2_normalize(atlas["U_out"].astype(np.float64))
    W64 = row_l2_normalize(atlas["W_in"].astype(np.float64))
    gpt2_tok = AutoTokenizer.from_pretrained(str(GPT2_SNAP), local_files_only=True)

    w3a = run_pillar_w3a(U64, W64, gpt2_tok)
    w3b = run_pillar_w3b()

    # Family W3 Holm-7 contrasts (noun-clustered 40-cluster bootstrap on W3-a + BOTH accuracy & L2 err for Ridge on W3-b!)
    print("\n--- [Family W3 Holm-7 Confirmatory Contrasts (Noun-Clustered W3-a + Matched-Disturbance W3-b)] ---", flush=True)
    v_d2 = w3a["_vecs"]["test_d2"]
    nids_d2 = v_d2["_mat_subj_ids"]
    c_w3 = [
        ("H-W3.1_d2_block_orth_vs_span_del", paired_bootstrap_ci_p(
            cluster_by_noun(v_d2["wave14_block_orth_I32_Q32_cos"]["joint_in"] - v_d2["ctrl_span_deletion_only"]["joint_in"], nids_d2), seed=14031)),
        ("H-W3.2_d2_block_orth_vs_2vec_flat", paired_bootstrap_ci_p(
            cluster_by_noun(v_d2["wave14_block_orth_I32_Q32_cos"]["joint_in"] - v_d2["ctrl_2vec_flat_procrustes"]["joint_in"], nids_d2), seed=14032)),
        ("H-W3.3_d2_mahal_vs_asym_40w", paired_bootstrap_ci_p(
            cluster_by_noun(v_d2["wave14_block_orth_I32_Q32_mahal"]["mean_40way"] - v_d2["ctrl_asym_whitened_collapse"]["mean_40way"], nids_d2), seed=14033)),
        ("H-W3.4_L8_factored_vs_contractive", paired_wilcoxon_20(w3b["_acc_L8"]["subspace_factored_orth_O16"], w3b["_acc_L8"]["single_vec_contractive"])),
        ("H-W3.5a_L8_factored_vs_ridge_acc", paired_wilcoxon_20(w3b["_acc_L8"]["subspace_factored_orth_O16"], w3b["_acc_L8"]["unconstrained_ridge"])),
        ("H-W3.5b_L8_factored_vs_ridge_l2err", paired_wilcoxon_20(w3b["_err_L8"]["subspace_factored_orth_O16"], w3b["_err_L8"]["unconstrained_ridge"], higher_is_better=False)),
        ("H-W3.6_L8_factored_vs_abelian_data", paired_wilcoxon_20(w3b["_acc_L8"]["subspace_factored_orth_O16"], w3b["_acc_L8"]["commuting_abelian_norm"])),
    ]
    p_w3_adj = holm_adjust([c[1]["p_raw"] for c in c_w3])
    for (cname, crec), padj in zip(c_w3, p_w3_adj):
        crec["p_holm7"] = float(padj)
        gain_v = crec.get("mean_diff", crec.get("mean_gain", 0.0))
        crec["pass"] = bool(padj < 0.05 and gain_v > 0.0)
        print(f"  {cname:38s}: gain={gain_v:+.5f}, p_holm7={padj:.4e} -> {'PASS' if crec['pass'] else 'NULL'}", flush=True)

    # Extra non-primary diagnostic: factored O(16) vs block-factored commuting SO(2)^4 (+) SO(2)^4
    diag_vs_fact_ab = paired_wilcoxon_20(w3b["_acc_L8"]["subspace_factored_orth_O16"], w3b["_acc_L8"]["commuting_factored_SO2x4"])

    w4 = run_pillar_w4(U64, W64, gpt2_tok)
    w5 = run_pillar_w5(U64)

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "round": "R3",
        "elapsed_sec": float(time.perf_counter() - t0),
        "device": "cpu_float64_only",
        "provenance": {
            "preregistration_sha256": sha256_file(PREREG_MD),
            "preregistration_git_commit": prereg_r1_commit,
            "preregistration_r2_addendum_sha256": sha256_file(PREREG_R2_MD) if PREREG_R2_MD.exists() else None,
            "code_git_commit_wayfaring": code_git_wayfaring,
            "code_git_commit_platonic": code_git_platonic,
            "wave14_module_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "wave14_continuous_fiber.py"),
            "script_sha256": sha256_file(Path(__file__)),
            "atlas_cache_sha256": sha256_file(atlas_path),
            "track_b_probes_sha256": sha256_file(ROOT / "track_b_probes.py"),
        },
        "pillar_w3a_real_50k_english": {k: v for k, v in w3a.items() if k != "_vecs"},
        "pillar_w3b_multistep_depth8": {k: v for k, v in w3b.items() if not k.startswith("_")},
        "pillar_w3b_L8_vs_factored_abelian_diag": diag_vs_fact_ab,
        "pillar_w3_contrasts_holm7": {k: v for k, v in c_w3},
        "pillar_w4_affine_reflection": w4,
        "pillar_w5_contrastive_basins": w5,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[Wave 14 W3/W4/W5 R3] DONE in {time.perf_counter() - t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

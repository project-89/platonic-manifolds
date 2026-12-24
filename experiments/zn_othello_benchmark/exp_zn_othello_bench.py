#!/usr/bin/env python3
"""
ZN-OTHELLO-01: Reusable Pure-Physics Othello Living-Mind Benchmark Harness
==========================================================================

Four reusable, zero-neural-network, zero-SGD diagnostic suites evaluating
pure-physics sequence realizations and living open-law coupled-oscillator cores
purely from anonymous 8x8 Othello move transcripts (ZERO coordinates, ZERO
Othello rules, ZERO player colors, and ZERO pass markers leaked to any engine):

  Suite 1 — Emergent 2D Board Geometry (Zero Coordinates Supplied):
    Tests recovery of 8x8 2D board distance, 8-/4-connected adjacency,
    distance-controlled collinear capture-line geometry, and 5-fold CV 2D
    coordinate R^2 purely from anonymous move transcripts.

  Suite 2 — Legal-Move Accuracy, Legal Mass & Perplexity by Depth (ply 1..55):
    Evaluates Uniform, Unigram, Pairwise Bigram, Classical Balanced WFA
    (tracking exact raw negative scores), Born-QMPS (r=32, 64, 128; 0 negatives),
    compiled Living U8 (`dK/dt != 0`) vs Frozen U8 (`dK/dt = 0`) vs Shuffled-Order
    U8, and Combined Born-QMPS + Living/Frozen U8 across Opening (1-12),
    Midgame (13-36), Endgame (37-55), and per-ply curves.

  Suite 3 — Latent Board-State Readout & Counterfactual Square-Flip Probe:
    Closed-form linear ridge readout (fitted strictly on val split, tested on
    disjoint test split) probing 3-class occupancy, empty-vs-occupied memory,
    conditional own-vs-opponent flip tracking, and center-4 pure flip parity vs
    within-ply shuffled-label null; plus honest geometric counterfactual
    single-square flip intervention vs matched-norm random & wrong-square controls.

  Suite 4 — Unannounced Mid-Stream Rule-Shift Adaptation (`dK/dt != 0` vs `dK/dt = 0`):
    Three-phase continual stream (Standard -> Unannounced Locked Outer Ring ->
    Unannounced Reopened Outer Ring + Locked Inner Box) with strictly causal
    scalar legality feedback (no shift flags, no ban lists), comparing frozen
    baselines, permanent-blacklist heuristic, Living Born-CLR, compiled Living U8
    vs Frozen U8, and Combined Born+U8 Living vs Frozen via exact paired per-game
    sign-flip tests with Holm-Bonferroni correction.

Epistemic Tier: PRELIMINARY / EXPLORATORY.
Runtime Purity: Pure Python stdlib + NumPy (+ read-only ctypes to frozen U8);
ZERO neural networks, ZERO SGD, ZERO bare asserts (`-IB` == `-IBO` parity).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zero_nn.othello_harness import (  # noqa: E402
    CENTER_CELL64,
    DEFAULT_U8_BUILD_ID,
    DEFAULT_U8_ROOT,
    NUM_PLAYABLE,
    PLAYABLE_SQUARES,
    PLAYABLE_TO_CELL64,
    BornPlusU8Engine,
    BornQMPSHankelEngine,
    ClassicalWFAEngine,
    LivingBornCLREngine,
    LivingU8Config,
    LivingU8OthelloEngine,
    OthelloBoard,
    OthelloDataset,
    OthelloEngine,
    OthelloGame,
    PairwiseBigramPPMIEngine,
    SymbolCipher,
    UniformOthelloEngine,
    UnigramOthelloEngine,
    compute_empirical_hankel_cca_embeddings,
    generate_othello_dataset,
    play_random_othello_game,
    tie_aware_top1_legal,
    tie_aware_topk_legal_precision,
)
from zero_nn.path_hygiene import verify_zero_path_leaks  # noqa: E402


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


# --------------------------------------------------------------------------- #
# Provenance & Exact Statistical Helpers
# --------------------------------------------------------------------------- #


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def compute_pre_run_bundle_sha256() -> Tuple[str, Dict[str, str]]:
    """Deterministic SHA-256 bundle over core harness, benchmark, and test files."""
    files = [
        REPO_ROOT / "zero_nn" / "othello_harness.py",
        REPO_ROOT / "experiments" / "zn_othello_benchmark" / "exp_zn_othello_bench.py",
        REPO_ROOT / "tests" / "test_othello_harness.py",
    ]
    per_file: Dict[str, str] = {}
    bundle = hashlib.sha256()
    for p in files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        dig = _sha256_file(p) if p.is_file() else "MISSING"
        per_file[rel] = dig
        bundle.update(f"{rel}:{dig}\n".encode("utf-8"))
    return bundle.hexdigest(), per_file


def get_git_provenance() -> Dict[str, Any]:
    def _run(args: Sequence[str]) -> str:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    try:
        head = _run(["rev-parse", "HEAD"])
        branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
        status = _run(["status", "--porcelain"])
        dirty = len(status) > 0
    except Exception:
        head, branch, dirty = "UNKNOWN", "UNKNOWN", True
    return {"git_head": head, "git_branch": branch, "dirty": bool(dirty)}


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Exact mid-rank computation handling ties cleanly (zero scipy)."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(float(arr[order[j]]) - float(arr[order[i]])) <= 1e-12:
            j += 1
        avg_r = 0.5 * (float(i + 1) + float(j))
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    rx = rx - float(np.mean(rx))
    ry = ry - float(np.mean(ry))
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def exact_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC with exact tie mid-ranks."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=bool).reshape(-1)
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _average_ranks(s)
    sum_pos_ranks = float(np.sum(ranks[y]))
    u = sum_pos_ranks - 0.5 * float(n_pos * (n_pos + 1))
    return float(u / float(n_pos * n_neg))


def paired_sign_flip_pvalue(
    diffs: Sequence[float],
    *,
    max_exact_n: int = 12,
    n_mc: int = 4096,
    seed: int = 777,
) -> Dict[str, Any]:
    """
    One-sided paired sign-flip permutation test testing H1: mean(diffs) > 0.
    Uses exact complete 2^N enumeration whenever N <= max_exact_n; otherwise
    deterministic Monte Carlo sign-flips (always including the observed sign vector).
    """
    arr = np.asarray(diffs, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    _require(n >= 1, "Need >= 1 paired difference")
    obs_mean = float(np.mean(arr))
    n_pos = int(np.sum(arr > 1e-12))
    n_neg = int(np.sum(arr < -1e-12))

    if n <= max_exact_n:
        n_perm = 1 << n
        # Vectorized exact enumeration over all 2^n sign vectors
        idx = np.arange(n_perm, dtype=np.uint32)[:, None]
        bits = (idx >> np.arange(n, dtype=np.uint32)[None, :]) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_means = (signs @ arr) / float(n)
        ge = int(np.sum(perm_means >= obs_mean - 1e-15))
        p_val = float(ge / float(n_perm))
        mode = "exact"
    else:
        rng = np.random.default_rng(int(seed))
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_mc - 1, n))
        perm_means = (signs @ arr) / float(n)
        ge = 1 + int(np.sum(perm_means >= obs_mean - 1e-15))
        n_perm = int(n_mc)
        p_val = float(ge / float(n_perm))
        mode = "monte_carlo"

    return {
        "n_units": n,
        "mean_diff": obs_mean,
        "std_diff": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "p_raw": p_val,
        "n_permutations": int(n_perm),
        "test_mode": mode,
    }


def apply_holm_bonferroni(tests: Dict[str, Dict[str, Any]], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """Apply exact Holm-Bonferroni step-down family-wise correction across a dict of tests."""
    keys = list(tests.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: (float(tests[k]["p_raw"]), k))
    out: Dict[str, Dict[str, Any]] = {}
    running_max = 0.0
    for rank_idx, k in enumerate(order):
        mult = m - rank_idx
        p_adj = min(1.0, max(running_max, float(tests[k]["p_raw"]) * float(mult)))
        running_max = p_adj
        rec = dict(tests[k])
        rec["p_holm"] = float(p_adj)
        rec["holm_passed"] = bool(p_adj < alpha and float(rec["mean_diff"]) > 0.0)
        out[k] = rec
    return {k: out[k] for k in keys}


# --------------------------------------------------------------------------- #
# Suite 1: Emergent 2D Board Geometry (Zero Coordinates Supplied)
# --------------------------------------------------------------------------- #


def _evaluate_embedding_geometry(
    emb: np.ndarray,
    cipher: SymbolCipher,
    *,
    n_perm: int = 0,
    perm_seed: int = 101,
) -> Dict[str, Any]:
    """
    Evaluate 2D Othello board geometry recovery from anonymous symbol embeddings
    `emb` of shape `(60, d)` against evaluator-private true `(r, c)` coordinates.

    - Exact equal-distance stratified capture-line test strictly on squared
      distances d^2 in {25, 50} (the ONLY 8x8 distances containing both on-ray
      and off-ray pairs -> mathematically exact 0.500 AUROC / 0.000 gap for ANY
      pure distance function f(d_2D), ZERO distance confound!).
    - Evaluator-fixed 5-fold CV over canonical physical squares 0..59 (mapped
      via `cipher.sq_to_sym`) so `cv5_coord_r2` is 100% cipher-invariant!
    """
    coords = cipher.sym_coords()
    E = np.asarray(emb, dtype=np.float64)
    V, d = E.shape
    _require(V == NUM_PLAYABLE and coords.shape == (NUM_PLAYABLE, 2), "Invalid geometry shapes")
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    En = E / np.maximum(norms, 1e-12)
    S = En @ En.T  # (60, 60) cosine similarity matrix

    iu, ju = np.triu_indices(V, k=1)
    sim_pairs = S[iu, ju]

    dr = coords[iu, 0] - coords[ju, 0]
    dc = coords[iu, 1] - coords[ju, 1]
    d2_int = np.rint(dr * dr + dc * dc).astype(np.int64)
    dist = np.sqrt(d2_int.astype(np.float64))
    cheb = np.maximum(np.abs(dr), np.abs(dc))
    manh = np.abs(dr) + np.abs(dc)

    adj8 = cheb <= 1.0 + 1e-9
    adj4 = manh <= 1.0 + 1e-9

    rho_neg_dist = spearman_corr(sim_pairs, -dist)
    auroc_adj8 = exact_auroc(sim_pairs, adj8)
    auroc_adj4 = exact_auroc(sim_pairs, adj4)

    # Mean Precision@neighbors for 8-connected neighbors (tie-aware)
    p8_list: List[float] = []
    for i in range(V):
        other_mask = np.ones(V, dtype=bool)
        other_mask[i] = False
        dr_i = np.abs(coords[:, 0] - coords[i, 0])
        dc_i = np.abs(coords[:, 1] - coords[i, 1])
        nbr_i = (np.maximum(dr_i, dc_i) <= 1.0 + 1e-9) & other_mask
        n_nbr = int(np.sum(nbr_i))
        if n_nbr > 0:
            scores_i = S[i].copy()
            scores_i[i] = -1e9
            p8_list.append(tie_aware_topk_legal_precision(scores_i, nbr_i, k=n_nbr))
    mean_prec_nbr = float(np.mean(p8_list))

    # Exact distance-matched collinearity contrasts strictly on exact-distance strata
    # where BOTH on-ray and off-ray pairs exist (d^2 in {25, 50} on an 8x8 board!).
    # Subtracting exact stratum mean within each exact d^2 yields EXACT 0.500 AUROC
    # and EXACT 0.000 gap for any pure distance surrogate f(d_2D) (ZERO distance confound!).
    same_ray = (np.abs(dr) < 1e-9) | (np.abs(dc) < 1e-9) | (np.abs(np.abs(dr) - np.abs(dc)) < 1e-9)
    strat_u_num = 0.0
    strat_u_den = 0.0
    strat_gaps: List[float] = []
    strat_weights: List[int] = []
    per_d2_gaps: Dict[int, float] = {}
    for d2_val in (25, 50):
        m_d2 = d2_int == d2_val
        m_on = m_d2 & same_ray
        m_off = m_d2 & (~same_ray)
        n_on = int(np.sum(m_on))
        n_off = int(np.sum(m_off))
        if n_on > 0 and n_off > 0:
            s_sub = sim_pairs[m_d2]
            y_sub = same_ray[m_d2]
            auc_d = exact_auroc(s_sub, y_sub)
            strat_u_num += auc_d * float(n_on * n_off)
            strat_u_den += float(n_on * n_off)
            gap_d = float(np.mean(sim_pairs[m_on]) - np.mean(sim_pairs[m_off]))
            per_d2_gaps[d2_val] = gap_d
            strat_gaps.append(gap_d)
            strat_weights.append(n_on + n_off)
    exact_matched_auroc = float(strat_u_num / max(strat_u_den, 1.0)) if strat_u_den > 0.0 else 0.5
    exact_matched_gap = (
        float(np.average(strat_gaps, weights=strat_weights)) if strat_gaps else 0.0
    )

    # Conservative farther-on-ray vs closer-off-ray test: diagonal (2,2) [d=2.83] vs knight (2,1) [d=2.24]
    diag22 = (np.abs(np.abs(dr) - 2.0) < 1e-9) & (np.abs(np.abs(dc) - 2.0) < 1e-9)
    knight21 = ((np.abs(np.abs(dr) - 2.0) < 1e-9) & (np.abs(np.abs(dc) - 1.0) < 1e-9)) | (
        (np.abs(np.abs(dr) - 1.0) < 1e-9) & (np.abs(np.abs(dc) - 2.0) < 1e-9)
    )
    diag22_vs_knight21_gap = float(np.mean(sim_pairs[diag22]) - np.mean(sim_pairs[knight21]))

    # Cipher-invariant evaluator-fixed 5-fold CV ridge regression over physical squares 0..59
    rng_cv = np.random.default_rng(31415)
    phys_perm = rng_cv.permutation(V)
    sym_perm = cipher.sq_to_sym[phys_perm]  # exact same physical-square folds under ANY cipher!
    preds = np.zeros((V, 2), dtype=np.float64)
    ridge_lam = 1.0
    for fold in range(5):
        te_idx = sym_perm[fold::5]
        tr_mask = np.ones(V, dtype=bool)
        tr_mask[te_idx] = False
        X_tr = np.hstack([En[tr_mask], np.ones((int(np.sum(tr_mask)), 1), dtype=np.float64)])
        Y_tr = coords[tr_mask]
        X_te = np.hstack([En[te_idx], np.ones((te_idx.size, 1), dtype=np.float64)])
        reg = ridge_lam * np.eye(d + 1, dtype=np.float64)
        reg[-1, -1] = 1e-8  # unpenalized intercept
        W = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)
        preds[te_idx] = X_te @ W
    ss_res = float(np.sum((coords - preds) ** 2))
    ss_tot = float(np.sum((coords - np.mean(coords, axis=0, keepdims=True)) ** 2))
    cv5_coord_r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    out: Dict[str, Any] = {
        "embedding_dim": int(d),
        "spearman_neg_dist_2d": float(rho_neg_dist),
        "adj8_auroc": float(auroc_adj8),
        "adj4_auroc": float(auroc_adj4),
        "mean_prec_at_neighbors": float(mean_prec_nbr),
        "exact_matched_dist_collinear_auroc": float(exact_matched_auroc),
        "exact_matched_dist_collinear_gap": float(exact_matched_gap),
        "exact_d25_collinear_gap": float(per_d2_gaps.get(25, 0.0)),
        "exact_d50_collinear_gap": float(per_d2_gaps.get(50, 0.0)),
        "diag22_vs_knight21_gap": float(diag22_vs_knight21_gap),
        "cv5_coord_r2": float(cv5_coord_r2),
    }

    if n_perm > 0:
        rng_p = np.random.default_rng(int(perm_seed))
        ge_rho = 1
        ge_adj = 1
        for _ in range(n_perm):
            p_ord = rng_p.permutation(V)
            Sp = S[np.ix_(p_ord, p_ord)][iu, ju]
            if spearman_corr(Sp, -dist) >= rho_neg_dist - 1e-15:
                ge_rho += 1
            if exact_auroc(Sp, adj8) >= auroc_adj8 - 1e-15:
                ge_adj += 1
        out["perm_p_spearman_neg_dist"] = float(ge_rho / float(n_perm + 1))
        out["perm_p_adj8_auroc"] = float(ge_adj / float(n_perm + 1))
        out["n_perm"] = int(n_perm)
    return out


def run_suite1_board_geometry(
    engines: Dict[str, OthelloEngine],
    train_sym_games: Sequence[Sequence[int]],
    cipher: SymbolCipher,
    *,
    n_perm: int = 500,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    perm_targets = {
        "born_qmps_r64",
        "born_qmps_r128",
        "pairwise_bigram",
        "u8_living",
    }
    for name, eng in engines.items():
        emb = eng.get_symbol_embeddings()
        if emb is None:
            continue
        np_i = n_perm if name in perm_targets else 0
        results[name] = _evaluate_embedding_geometry(emb, cipher, n_perm=np_i, perm_seed=1000 + len(results))

    # Standalone empirical past->future CCA-normalized Hankel count-table geometry
    # (labeled transparently as empirical Hankel-CCA, distinct from fitted Kraus operators!)
    cca_emb = compute_empirical_hankel_cca_embeddings(train_sym_games, vocab_size=NUM_PLAYABLE, rank=16)
    results["empirical_hankel_cca_r16"] = _evaluate_embedding_geometry(
        cca_emb, cipher, n_perm=n_perm, perm_seed=1900
    )

    # Full Kraus operator Frobenius geometry (rank-r operators centered across symbols)
    born64_eng = engines["born_qmps_r64"]
    if isinstance(born64_eng, BornQMPSHankelEngine) and born64_eng.K_ops is not None:
        k_flat = born64_eng.K_ops.reshape(NUM_PLAYABLE, -1)
        k_cent = k_flat - np.mean(k_flat, axis=0, keepdims=True)
        results["born_qmps_r64_kraus_ops"] = _evaluate_embedding_geometry(k_cent, cipher, n_perm=0)

    # Shuffled-symbol null using empirical Hankel-CCA embeddings under an independent random cipher
    null_cipher = SymbolCipher.from_seed(cipher.seed + 54321)
    results["shuffled_symbol_null"] = _evaluate_embedding_geometry(cca_emb, null_cipher, n_perm=0)
    return {"models": results}


# --------------------------------------------------------------------------- #
# Suite 2: Legal-Move Accuracy, Legal Mass & Perplexity by Depth (ply 1..55)
# --------------------------------------------------------------------------- #


DEPTH_BINS: Tuple[Tuple[str, int, int], ...] = (
    ("opening_1_12", 1, 12),
    ("midgame_13_36", 13, 36),
    ("endgame_37_55", 37, 55),
    ("all_1_55", 1, 55),
)


def _evaluate_engine_suite2(
    engine: OthelloEngine,
    test_games: Sequence[OthelloGame],
    *,
    floor_eps: float = 1e-6,
    record_per_ply: bool = False,
) -> Dict[str, Any]:
    V = NUM_PLAYABLE
    bin_acc: Dict[str, Dict[str, List[float]]] = {
        bname: {
            "top1_legal": [],
            "top_min3_legal_prec": [],
            "prec_at_L": [],
            "legal_mass": [],
            "played_viol_mass": [],
            "nll": [],
            "oracle_nll": [],
        }
        for bname, _, _ in DEPTH_BINS
    }
    per_game_lmass: List[float] = []
    per_game_top1: List[float] = []
    per_game_nll: List[float] = []
    per_game_open_lmass: List[float] = []
    per_game_open_nll: List[float] = []

    per_ply_acc: Dict[int, Dict[str, List[float]]] = {
        ply: {"top1_legal": [], "legal_mass": [], "nll": [], "oracle_nll": []}
        for ply in range(1, 56)
    }

    total_neg_count = 0
    total_score_entries = 0
    min_raw_score = float("inf")
    total_plies = 0

    for g in test_games:
        engine.reset_game()
        played_mask = np.zeros(V, dtype=bool)
        g_lm: List[float] = []
        g_t1: List[float] = []
        g_nll: List[float] = []
        g_olm: List[float] = []
        g_onll: List[float] = []

        for t, sym in enumerate(g.sym_moves):
            ply = t + 1
            if ply > 55:
                break
            p, diag = engine.predict_next_distribution()
            total_neg_count += int(diag.get("raw_negative_count", 0))
            total_score_entries += V
            mr = float(diag.get("min_raw_score", float(np.min(p))))
            if mr < min_raw_score:
                min_raw_score = mr

            lmask = g.legal_sym_masks[t]
            n_legal = int(np.sum(lmask))
            _require(n_legal >= 1, "Empty legal mask in test game")
            t1 = tie_aware_top1_legal(p, lmask)
            t3 = tie_aware_topk_legal_precision(p, lmask, k=min(3, n_legal))
            pL = tie_aware_topk_legal_precision(p, lmask, k=n_legal)
            lm = float(np.sum(p[lmask]))
            pv = float(np.sum(p[played_mask])) if bool(np.any(played_mask)) else 0.0
            p_safe = (1.0 - floor_eps) * float(p[int(sym)]) + floor_eps / float(V)
            nll = -math.log(max(p_safe, 1e-30))
            or_nll = math.log(float(n_legal))

            for bname, lo, hi in DEPTH_BINS:
                if lo <= ply <= hi:
                    ba = bin_acc[bname]
                    ba["top1_legal"].append(t1)
                    ba["top_min3_legal_prec"].append(t3)
                    ba["prec_at_L"].append(pL)
                    ba["legal_mass"].append(lm)
                    ba["played_viol_mass"].append(pv)
                    ba["nll"].append(nll)
                    ba["oracle_nll"].append(or_nll)

            if record_per_ply:
                pp = per_ply_acc[ply]
                pp["top1_legal"].append(t1)
                pp["legal_mass"].append(lm)
                pp["nll"].append(nll)
                pp["oracle_nll"].append(or_nll)

            g_lm.append(lm)
            g_t1.append(t1)
            g_nll.append(nll)
            if ply <= 12:
                g_olm.append(lm)
                g_onll.append(nll)

            played_mask[int(sym)] = True
            total_plies += 1
            engine.observe_move(int(sym))

        per_game_lmass.append(float(np.mean(g_lm)))
        per_game_top1.append(float(np.mean(g_t1)))
        per_game_nll.append(float(np.mean(g_nll)))
        per_game_open_lmass.append(float(np.mean(g_olm)))
        per_game_open_nll.append(float(np.mean(g_onll)))

    bins_summary: Dict[str, Any] = {}
    for bname, _, _ in DEPTH_BINS:
        ba = bin_acc[bname]
        mean_nll = float(np.mean(ba["nll"]))
        mean_or = float(np.mean(ba["oracle_nll"]))
        bins_summary[bname] = {
            "n_plies": int(len(ba["nll"])),
            "top1_legal": float(np.mean(ba["top1_legal"])),
            "top_min3_legal_prec": float(np.mean(ba["top_min3_legal_prec"])),
            "prec_at_L": float(np.mean(ba["prec_at_L"])),
            "legal_mass": float(np.mean(ba["legal_mass"])),
            "played_violation_mass": float(np.mean(ba["played_viol_mass"])),
            "mean_nll": mean_nll,
            "perplexity": float(math.exp(mean_nll)),
            "oracle_nll": mean_or,
            "oracle_ppl": float(math.exp(mean_or)),
            "kl_to_oracle": float(mean_nll - mean_or),
        }

    out: Dict[str, Any] = {
        "bins": bins_summary,
        "total_plies": int(total_plies),
        "raw_negative_score_count": int(total_neg_count),
        "raw_negative_score_rate": float(total_neg_count / max(total_score_entries, 1)),
        "min_raw_score": float(min_raw_score),
        "diagnostics": engine.diagnostics(),
        "per_game": {
            "legal_mass": per_game_lmass,
            "top1_legal": per_game_top1,
            "mean_nll": per_game_nll,
            "opening_legal_mass": per_game_open_lmass,
            "opening_mean_nll": per_game_open_nll,
        },
    }
    if record_per_ply:
        curve: List[Dict[str, Any]] = []
        for ply in range(1, 56):
            pp = per_ply_acc[ply]
            if not pp["nll"]:
                continue
            curve.append(
                {
                    "ply": int(ply),
                    "top1_legal": float(np.mean(pp["top1_legal"])),
                    "legal_mass": float(np.mean(pp["legal_mass"])),
                    "mean_nll": float(np.mean(pp["nll"])),
                    "oracle_nll": float(np.mean(pp["oracle_nll"])),
                }
            )
        out["per_ply_curve"] = curve
        # Identify exact diagnostic fade ply where top1_legal first drops below 0.50 and 0.30
        fade_50 = next((c["ply"] for c in curve if c["top1_legal"] < 0.50), None)
        fade_30 = next((c["ply"] for c in curve if c["top1_legal"] < 0.30), None)
        out["first_ply_below_50pct_top1"] = fade_50
        out["first_ply_below_30pct_top1"] = fade_30
    return out


def run_suite2_depth_benchmark(
    engines: Dict[str, OthelloEngine],
    test_games: Sequence[OthelloGame],
) -> Dict[str, Any]:
    curve_targets = {
        "pairwise_bigram",
        "classical_wfa_r64",
        "born_qmps_r64",
        "born_qmps_r128",
        "u8_living",
        "born64_plus_u8_living",
    }
    model_res: Dict[str, Any] = {}
    for name, eng in engines.items():
        model_res[name] = _evaluate_engine_suite2(
            eng, test_games, record_per_ply=(name in curve_targets)
        )

    # Exact paired per-game comparisons
    paired_raw: Dict[str, Dict[str, Any]] = {}
    def _add_pair(key: str, a_name: str, b_name: str, field: str, invert: bool = False) -> None:
        if a_name not in model_res or b_name not in model_res:
            return
        va = np.asarray(model_res[a_name]["per_game"][field], dtype=np.float64)
        vb = np.asarray(model_res[b_name]["per_game"][field], dtype=np.float64)
        diffs = (vb - va) if invert else (va - vb)
        paired_raw[key] = paired_sign_flip_pvalue(diffs, seed=200 + len(paired_raw))

    _add_pair("born64_vs_uniform_lmass", "born_qmps_r64", "uniform", "legal_mass")
    _add_pair("born64_vs_bigram_opening_lmass", "born_qmps_r64", "pairwise_bigram", "opening_legal_mass")
    _add_pair("born128_vs_bigram_opening_lmass", "born_qmps_r128", "pairwise_bigram", "opening_legal_mass")
    _add_pair("born64_vs_wfa64_lmass", "born_qmps_r64", "classical_wfa_r64", "legal_mass")
    _add_pair("u8_living_vs_frozen_lmass", "u8_living", "u8_frozen_birth", "legal_mass")
    _add_pair("u8_living_vs_shuffled_lmass", "u8_living", "u8_shuffled_order", "legal_mass")
    _add_pair("born64_u8_live_vs_frz_lmass", "born64_plus_u8_living", "born64_plus_u8_frozen", "legal_mass")

    return {
        "models": model_res,
        "paired_tests": apply_holm_bonferroni(paired_raw, alpha=0.05),
    }


# --------------------------------------------------------------------------- #
# Suite 3: Latent Board-State Linear Readout & Counterfactual Square-Flip Probe
# --------------------------------------------------------------------------- #


def _collect_engine_states_and_boards(
    engine: OthelloEngine,
    games: Sequence[OthelloGame],
    *,
    max_ply: int = 55,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    states: List[np.ndarray] = []
    boards: List[np.ndarray] = []
    plies: List[int] = []
    for g in games:
        _require(g.rel_boards.shape[0] == len(g.sym_moves), "Board snapshots required for Suite 3")
        engine.reset_game()
        for t, sym in enumerate(g.sym_moves):
            ply = t + 1
            if ply > max_ply:
                break
            st = engine.extract_state()
            _require(st is not None, f"Engine {engine.name} returned None state")
            states.append(np.asarray(st, dtype=np.float64).reshape(-1))
            boards.append(g.rel_boards[t])
            plies.append(ply)
            engine.observe_move(int(sym))
    return (
        np.stack(states, axis=0),
        np.stack(boards, axis=0),
        np.asarray(plies, dtype=np.int64),
    )


def _balanced_acc_multiclass(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[int]) -> float:
    recalls: List[float] = []
    for c in classes:
        mask = y_true == c
        if bool(np.any(mask)):
            recalls.append(float(np.mean(y_pred[mask] == c)))
    return float(np.mean(recalls)) if recalls else 0.0


def _fit_linear_board_probe(
    X_tr: np.ndarray,
    B_tr: np.ndarray,
    ridge_lam: float = 1.0,
) -> np.ndarray:
    """
    Closed-form linear ridge probe (ZERO SGD, ZERO neural net!) mapping internal
    state `X_tr (N, d)` -> 3-class one-hot `(empty=0, own=+1, opp=-1)` across all
    64 squares simultaneously. Returns W of shape `(d + 1, 64, 3)`.
    """
    N, d = X_tr.shape
    X_aug = np.hstack([X_tr, np.ones((N, 1), dtype=np.float64)])
    Y = np.zeros((N, 64 * 3), dtype=np.float64)
    # class 0: empty (0), class 1: own (+1), class 2: opp (-1)
    Y[:, 0::3] = (B_tr == 0).astype(np.float64)
    Y[:, 1::3] = (B_tr == 1).astype(np.float64)
    Y[:, 2::3] = (B_tr == -1).astype(np.float64)
    reg = ridge_lam * np.eye(d + 1, dtype=np.float64)
    reg[-1, -1] = 1e-8
    W_flat = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y)
    return W_flat.reshape((d + 1, 64, 3))


def _score_board_probe(
    W: np.ndarray,
    X_te: np.ndarray,
    B_te: np.ndarray,
    plies_te: np.ndarray,
) -> Dict[str, Any]:
    N = X_te.shape[0]
    X_aug = np.hstack([X_te, np.ones((N, 1), dtype=np.float64)])
    scores = np.einsum("nd,dck->nck", X_aug, W)  # (N, 64, 3)
    # Labels mapped to {0: empty, 1: own, 2: opp}
    Y_cls = np.where(B_te == 0, 0, np.where(B_te == 1, 1, 2))
    pred_cls = np.argmax(scores, axis=2)

    out_bins: Dict[str, Any] = {}
    for bname, lo, hi in DEPTH_BINS:
        m = (plies_te >= lo) & (plies_te <= hi)
        if not bool(np.any(m)):
            continue
        yt = Y_cls[m]
        yp = pred_cls[m]
        sc = scores[m]

        ba_3cls: List[float] = []
        ba_occ: List[float] = []
        ba_col_occ: List[float] = []
        for cell in PLAYABLE_TO_CELL64:
            y_c = yt[:, cell]
            p_c = yp[:, cell]
            ba_3cls.append(_balanced_acc_multiclass(y_c, p_c, (0, 1, 2)))
            # Empty (0) vs Occupied (1 or 2)
            y_occ = (y_c > 0).astype(np.int64)
            p_occ = (np.maximum(sc[:, cell, 1], sc[:, cell, 2]) > sc[:, cell, 0]).astype(np.int64)
            if bool(np.any(y_occ == 0)) and bool(np.any(y_occ == 1)):
                ba_occ.append(_balanced_acc_multiclass(y_occ, p_occ, (0, 1)))
            # Conditional own (1) vs opp (2) strictly on occupied positions
            occ_m = y_c > 0
            if bool(np.any(y_c[occ_m] == 1)) and bool(np.any(y_c[occ_m] == 2)):
                p_col = np.where(sc[occ_m, cell, 1] >= sc[occ_m, cell, 2], 1, 2)
                ba_col_occ.append(_balanced_acc_multiclass(y_c[occ_m], p_col, (1, 2)))

        ba_center: List[float] = []
        for cell in CENTER_CELL64:
            y_c = yt[:, cell]
            p_col = np.where(sc[:, cell, 1] >= sc[:, cell, 2], 1, 2)
            if bool(np.any(y_c == 1)) and bool(np.any(y_c == 2)):
                ba_center.append(_balanced_acc_multiclass(y_c, p_col, (1, 2)))

        out_bins[bname] = {
            "n_positions": int(np.sum(m)),
            "playable60_3class_bal_acc": float(np.mean(ba_3cls)) if ba_3cls else 0.0,
            "playable60_occupied_vs_empty_bal_acc": float(np.mean(ba_occ)) if ba_occ else 0.0,
            "playable60_own_vs_opp_on_occupied_bal_acc": float(np.mean(ba_col_occ)) if ba_col_occ else 0.0,
            "center4_own_vs_opp_bal_acc": float(np.mean(ba_center)) if ba_center else 0.0,
        }
    return out_bins


def _geodesic_rotate_on_sphere(state: np.ndarray, direction: np.ndarray, theta_rad: float) -> np.ndarray:
    """
    Exact geodesic rotation of unit vector `state` toward `direction` by exact angle
    `theta_rad` on S^{d-1}, ensuring identical angular displacement across targeted,
    wrong-square, and random-direction controls.
    """
    st = np.asarray(state, dtype=np.float64).reshape(-1)
    st = st / max(float(np.linalg.norm(st)), 1e-12)
    d_vec = np.asarray(direction, dtype=np.float64).reshape(-1)
    v_tan = d_vec - float(np.dot(d_vec, st)) * st
    n_tan = float(np.linalg.norm(v_tan))
    if n_tan <= 1e-12:
        return st.copy()
    v_tan = v_tan / n_tan
    out = math.cos(float(theta_rad)) * st + math.sin(float(theta_rad)) * v_tan
    return out / max(float(np.linalg.norm(out)), 1e-12)


def _collect_direct_query_states_and_boards(
    engine: LivingU8OthelloEngine,
    games: Sequence[OthelloGame],
    *,
    max_ply: int = 55,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    states: List[np.ndarray] = []
    boards: List[np.ndarray] = []
    plies: List[int] = []
    for g in games:
        engine.reset_game()
        for t, sym in enumerate(g.sym_moves):
            ply = t + 1
            if ply > max_ply:
                break
            states.append(engine.extract_direct_query_state())
            boards.append(g.rel_boards[t])
            plies.append(ply)
            engine.observe_move(int(sym))
    return (
        np.stack(states, axis=0),
        np.stack(boards, axis=0),
        np.asarray(plies, dtype=np.int64),
    )


def _run_counterfactual_square_flip_probe(
    engine: OthelloEngine,
    W_probe: np.ndarray,
    test_games: Sequence[OthelloGame],
    cipher: SymbolCipher,
    *,
    theta_rad: float = 0.35,
    cases_per_game: int = 4,
    seed: int = 909,
    use_direct_u8_query: bool = False,
    require_zero_intervention_identity: bool = True,
) -> Dict[str, Any]:
    """
    Honest geometric counterfactual single-square flip intervention probe:
      - Samples up to `cases_per_game` eligible single-disc flip positions across
        EVERY held-out test game (ply 8..32), eliminating pseudoreplication!
      - Applies exact geodesic spherical rotation (`theta_rad`) along the val-fitted
        linear probe direction so targeted, wrong-square, and random-direction
        interventions all share the EXACT same angular displacement on S^{d-1}.
      - Verifies zero-intervention identity (`TV(predict_from_state(st), predict_next_distribution())`)
        and aggregates paired contrasts PER GAME before exact/MC sign-flip inference!
    """
    rng = np.random.default_rng(int(seed))
    W_dir = W_probe[:-1, :, :]  # (d, 64, 3), excluding intercept
    d = W_dir.shape[0]

    per_game_targ: List[float] = []
    per_game_wrong: List[float] = []
    per_game_rand: List[float] = []
    per_game_vs_wrong: List[float] = []
    per_game_vs_rand: List[float] = []
    targ_added_list: List[float] = []
    targ_removed_list: List[float] = []
    zero_int_tvs: List[float] = []
    total_cases = 0

    for g in test_games:
        board = OthelloBoard()
        engine.reset_game()
        # Pre-select up to `cases_per_game` spread plies across [8, 32] deterministically
        target_plies = set(
            int(x) for x in rng.choice(np.arange(8, 33), size=min(cases_per_game, 25), replace=False)
        )
        g_t: List[float] = []
        g_w: List[float] = []
        g_r: List[float] = []

        for t, (sq, sym) in enumerate(zip(g.sq_moves, g.sym_moves)):
            ply = t + 1
            if ply in target_plies:
                if use_direct_u8_query and isinstance(engine, LivingU8OthelloEngine):
                    st = engine.extract_direct_query_state()
                else:
                    st_opt = engine.extract_state()
                    _require(st_opt is not None, "Engine missing state for counterfactual probe")
                    st = np.asarray(st_opt, dtype=np.float64).reshape(-1)
                st = st / max(float(np.linalg.norm(st)), 1e-12)
                p_direct, _ = engine.predict_next_distribution()
                p_base = engine.predict_from_state(st)
                _require(p_base is not None, "Engine missing predict_from_state")
                tv0 = 0.5 * float(np.sum(np.abs(p_base - p_direct)))
                zero_int_tvs.append(tv0)
                if require_zero_intervention_identity:
                    _require(
                        tv0 <= 1e-10,
                        f"Zero-intervention prediction identity violated on {engine.name}: TV={tv0}",
                    )

                rel = board.to_relative_board()
                occ_cells = [c for c in range(64) if int(rel[c]) != 0]
                if len(occ_cells) >= 2:
                    cand_order = [int(occ_cells[idx]) for idx in rng.permutation(len(occ_cells))]
                    base_legal = set(board.legal_moves())
                    chosen_cell: Optional[int] = None
                    added_syms: List[int] = []
                    removed_syms: List[int] = []
                    for cell in cand_order:
                        b_cf = board.with_flipped_cell64(cell)
                        if b_cf is None:
                            continue
                        cf_legal = set(b_cf.legal_moves())
                        add_sq = sorted(cf_legal - base_legal)
                        rem_sq = sorted(base_legal - cf_legal)
                        if add_sq or rem_sq:
                            chosen_cell = cell
                            added_syms = [int(cipher.sq_to_sym[x]) for x in add_sq]
                            removed_syms = [int(cipher.sq_to_sym[x]) for x in rem_sq]
                            break

                    if chosen_cell is not None:
                        cur_rel = int(rel[chosen_cell])
                        cur_cls, tgt_cls = (1, 2) if cur_rel == 1 else (2, 1)
                        v_targ = W_dir[:, chosen_cell, tgt_cls] - W_dir[:, chosen_cell, cur_cls]
                        if float(np.linalg.norm(v_targ - float(np.dot(v_targ, st)) * st)) > 1e-12:
                            others = [c for c in occ_cells if c != chosen_cell]
                            w_cell = int(others[int(rng.integers(0, len(others)))])
                            w_rel = int(rel[w_cell])
                            w_cur, w_tgt = (1, 2) if w_rel == 1 else (2, 1)
                            v_wrong = W_dir[:, w_cell, w_tgt] - W_dir[:, w_cell, w_cur]
                            v_rand = rng.standard_normal(d)

                            def _shift_for(v_dir: np.ndarray) -> Tuple[float, Optional[float], Optional[float]]:
                                st_cf = _geodesic_rotate_on_sphere(st, v_dir, theta_rad)
                                p_cf = engine.predict_from_state(st_cf)
                                _require(p_cf is not None, "predict_from_state returned None")
                                add_d = float(np.mean(p_cf[added_syms] - p_base[added_syms])) if added_syms else None
                                rem_d = float(np.mean(p_base[removed_syms] - p_cf[removed_syms])) if removed_syms else None
                                parts = [x for x in (add_d, rem_d) if x is not None]
                                return float(np.mean(parts)), add_d, rem_d

                            s_t, a_t, r_t = _shift_for(v_targ)
                            s_w, _, _ = _shift_for(v_wrong)
                            s_r, _, _ = _shift_for(v_rand)
                            g_t.append(s_t)
                            g_w.append(s_w)
                            g_r.append(s_r)
                            if a_t is not None:
                                targ_added_list.append(a_t)
                            if r_t is not None:
                                targ_removed_list.append(r_t)
                            total_cases += 1

            board.step(int(sq))
            engine.observe_move(int(sym))

        if g_t:
            mt, mw, mr = float(np.mean(g_t)), float(np.mean(g_w)), float(np.mean(g_r))
            per_game_targ.append(mt)
            per_game_wrong.append(mw)
            per_game_rand.append(mr)
            per_game_vs_wrong.append(mt - mw)
            per_game_vs_rand.append(mt - mr)

    vs_wrong = paired_sign_flip_pvalue(per_game_vs_wrong, seed=911)
    vs_rand = paired_sign_flip_pvalue(per_game_vs_rand, seed=912)
    return {
        "n_games": int(len(per_game_targ)),
        "n_total_cases": int(total_cases),
        "theta_rad": float(theta_rad),
        "zero_intervention_max_tv": float(max(zero_int_tvs)) if zero_int_tvs else 0.0,
        "zero_intervention_mean_tv": float(np.mean(zero_int_tvs)) if zero_int_tvs else 0.0,
        "zero_intervention_identity_enforced": bool(require_zero_intervention_identity),
        "targeted_mean_cf_shift": float(np.mean(per_game_targ)) if per_game_targ else 0.0,
        "wrong_square_mean_cf_shift": float(np.mean(per_game_wrong)) if per_game_wrong else 0.0,
        "random_dir_mean_cf_shift": float(np.mean(per_game_rand)) if per_game_rand else 0.0,
        "targeted_added_legality_prob_gain": float(np.mean(targ_added_list)) if targ_added_list else 0.0,
        "targeted_removed_legality_prob_drop": float(np.mean(targ_removed_list)) if targ_removed_list else 0.0,
        "vs_wrong_square": vs_wrong,
        "vs_random_dir": vs_rand,
    }


def run_suite3_board_readout_and_counterfactual(
    engines: Dict[str, OthelloEngine],
    val_games: Sequence[OthelloGame],
    test_games: Sequence[OthelloGame],
    cipher: SymbolCipher,
    *,
    cases_per_game: int = 4,
) -> Dict[str, Any]:
    probe_targets = [
        k for k in (
            "pairwise_bigram",
            "classical_wfa_r64",
            "born_qmps_r32",
            "born_qmps_r64",
            "born_qmps_r128",
            "u8_living",
            "u8_frozen_birth",
        )
        if k in engines
    ]

    readout_results: Dict[str, Any] = {}
    cf_results: Dict[str, Any] = {}
    cf_raw_tests: Dict[str, Dict[str, Any]] = {}

    for name in probe_targets:
        eng = engines[name]
        X_val, B_val, _ = _collect_engine_states_and_boards(eng, val_games)
        X_te, B_te, plies_te = _collect_engine_states_and_boards(eng, test_games)
        W = _fit_linear_board_probe(X_val, B_val, ridge_lam=0.1)
        readout_results[name] = _score_board_probe(W, X_te, B_te, plies_te)

        if name == "born_qmps_r64":
            rng_null = np.random.default_rng(3333)
            B_shuf = B_te.copy()
            for ply in range(1, 56):
                idx = np.where(plies_te == ply)[0]
                if idx.size > 1:
                    B_shuf[idx] = B_te[rng_null.permutation(idx)]
            readout_results["shuffled_label_null"] = _score_board_probe(W, X_te, B_shuf, plies_te)

        if name in ("born_qmps_r64", "born_qmps_r128"):
            cf = _run_counterfactual_square_flip_probe(
                eng,
                W,
                test_games,
                cipher,
                theta_rad=0.35,
                cases_per_game=cases_per_game,
                seed=900 + len(cf_results),
                require_zero_intervention_identity=True,
            )
            cf_results[name] = cf
            cf_raw_tests[f"{name}_vs_wrong_square"] = cf["vs_wrong_square"]
            cf_raw_tests[f"{name}_vs_random_dir"] = cf["vs_random_dir"]

        if name == "u8_living" and isinstance(eng, LivingU8OthelloEngine):
            # 1) Zero-intervention-exact direct query counterfactual (`TV == 0.0`)
            Xd_val, Bd_val, _ = _collect_direct_query_states_and_boards(eng, val_games)
            Wd = _fit_linear_board_probe(Xd_val, Bd_val, ridge_lam=0.1)
            cf_dir = _run_counterfactual_square_flip_probe(
                eng,
                Wd,
                test_games,
                cipher,
                theta_rad=0.35,
                cases_per_game=cases_per_game,
                seed=950,
                use_direct_u8_query=True,
                require_zero_intervention_identity=True,
            )
            cf_results["u8_living_direct_query"] = cf_dir
            cf_raw_tests["u8_living_direct_query_vs_wrong_square"] = cf_dir["vs_wrong_square"]
            cf_raw_tests["u8_living_direct_query_vs_random_dir"] = cf_dir["vs_random_dir"]

            # 2) Explicitly labeled separate relaxed-state diagnostic (documents TV to direct predict)
            cf_rel = _run_counterfactual_square_flip_probe(
                eng,
                W,
                test_games,
                cipher,
                theta_rad=0.35,
                cases_per_game=cases_per_game,
                seed=951,
                use_direct_u8_query=False,
                require_zero_intervention_identity=False,
            )
            cf_results["u8_living_relaxed_state_diagnostic"] = cf_rel

    return {
        "linear_board_readout": readout_results,
        "counterfactual_square_flip": cf_results,
        "counterfactual_holm_tests": apply_holm_bonferroni(cf_raw_tests, alpha=0.05),
    }


# --------------------------------------------------------------------------- #
# Suite 4: Unannounced Mid-Stream Rule-Shift Adaptation (dK/dt != 0 vs 0)
# --------------------------------------------------------------------------- #


def generate_suite4_rule_shift_stream(
    cipher: SymbolCipher,
    *,
    n_phase1: int,
    n_phase2: int,
    n_phase3: int,
    seed: int = 20269999,
    exclude_sq_moves: Optional[set[Tuple[int, ...]]] = None,
) -> List[Tuple[str, OthelloGame]]:
    """
    Generate a 3-phase continual Othello rule-shift stream (ZERO fallback),
    guaranteed disjoint from `exclude_sq_moves` (e.g. train/val/test games):
      Phase 1: standard Othello (all 60 playable squares open)
      Phase 2: unannounced Twist A ("lock_nw_border": 24 NW border squares locked)
      Phase 3: unannounced Reversal / Twist B ("lock_se_border": 24 NW squares REOPEN,
               24 strictly disjoint SE border squares locked)
    """
    rng = np.random.default_rng(int(seed))
    seen: set[Tuple[int, ...]] = set(exclude_sq_moves) if exclude_sq_moves is not None else set()
    stream: List[Tuple[str, OthelloGame]] = []
    for phase_name, twist, n_g in (
        ("phase1_standard", "standard", n_phase1),
        ("phase2_lock_nw_border", "lock_nw_border", n_phase2),
        ("phase3_reopen_nw_lock_se_border", "lock_se_border", n_phase3),
    ):
        added = 0
        attempts = 0
        while added < n_g:
            attempts += 1
            _require(attempts <= max(n_g * 20, 200), "Failed sampling unique Suite 4 games")
            g = play_random_othello_game(rng, cipher, twist=twist, record_boards=False)
            if g.sq_moves in seen:
                continue
            seen.add(g.sq_moves)
            stream.append((phase_name, g))
            added += 1
    return stream


def _evaluate_engine_suite4(
    engine: OthelloEngine,
    stream: Sequence[Tuple[str, OthelloGame]],
    *,
    floor_eps: float = 1e-6,
) -> Dict[str, Any]:
    """Strictly causal online evaluation: predict -> score -> feedback -> observe."""
    V = NUM_PLAYABLE
    phases = ("phase1_standard", "phase2_lock_nw_border", "phase3_reopen_nw_lock_se_border")
    phase_games: Dict[str, List[Dict[str, Any]]] = {p: [] for p in phases}
    total_dk = 0.0
    total_neg = 0

    for phase_name, g in stream:
        engine.reset_game()
        all_t1: List[float] = []
        all_lm: List[float] = []
        all_nll: List[float] = []
        tw_t1: List[float] = []
        tw_lm: List[float] = []
        tw_viol: List[float] = []
        tw_nll: List[float] = []

        for t, sym in enumerate(g.sym_moves):
            p, diag = engine.predict_next_distribution()
            total_neg += int(diag.get("raw_negative_count", 0))
            act_mask = g.legal_sym_masks[t]
            std_mask = g.std_legal_sym_masks[t]
            banned_std_mask = std_mask & (~act_mask)
            twist_active = bool(np.any(banned_std_mask))

            t1 = tie_aware_top1_legal(p, act_mask)
            lm = float(np.sum(p[act_mask]))
            p_safe = (1.0 - floor_eps) * float(p[int(sym)]) + floor_eps / float(V)
            nll = -math.log(max(p_safe, 1e-30))

            # Deterministic action choice for scalar consequence feedback
            chosen_sym = int(np.argmax(p))
            chosen_is_legal = bool(act_mask[chosen_sym])

            all_t1.append(t1)
            all_lm.append(lm)
            all_nll.append(nll)
            if twist_active:
                tw_t1.append(t1)
                tw_lm.append(lm)
                tw_viol.append(float(np.sum(p[banned_std_mask])))
                tw_nll.append(nll)

            # Strictly causal feedback AFTER prediction & scoring (zero shift flags, zero ban list!)
            fb = engine.adapt_feedback(
                chosen_sym=chosen_sym,
                is_legal=chosen_is_legal,
                actual_legal_sym=int(sym),
            )
            total_dk += float(fb.get("dk_norm", 0.0))
            engine.observe_move(int(sym))

        phase_games[phase_name].append(
            {
                "n_plies": len(g.sym_moves),
                "n_twist_active_plies": len(tw_lm),
                "all_top1_legal": float(np.mean(all_t1)),
                "all_legal_mass": float(np.mean(all_lm)),
                "all_mean_nll": float(np.mean(all_nll)),
                "twist_active_top1_legal": float(np.mean(tw_t1)) if tw_t1 else float(np.mean(all_t1)),
                "twist_active_legal_mass": float(np.mean(tw_lm)) if tw_lm else float(np.mean(all_lm)),
                "twist_violation_mass": float(np.mean(tw_viol)) if tw_viol else 0.0,
                "twist_active_mean_nll": float(np.mean(tw_nll)) if tw_nll else float(np.mean(all_nll)),
            }
        )

    phase_summary: Dict[str, Any] = {}
    for ph in phases:
        rows = phase_games[ph]
        half = len(rows) // 2
        late = rows[half:] if rows[half:] else rows
        phase_summary[ph] = {
            "n_games": len(rows),
            "all_top1_legal": float(np.mean([r["all_top1_legal"] for r in rows])),
            "all_legal_mass": float(np.mean([r["all_legal_mass"] for r in rows])),
            "all_mean_nll": float(np.mean([r["all_mean_nll"] for r in rows])),
            "twist_active_top1_legal": float(np.mean([r["twist_active_top1_legal"] for r in rows])),
            "twist_active_legal_mass": float(np.mean([r["twist_active_legal_mass"] for r in rows])),
            "twist_violation_mass": float(np.mean([r["twist_violation_mass"] for r in rows])),
            "late_half_twist_top1_legal": float(np.mean([r["twist_active_top1_legal"] for r in late])),
            "late_half_twist_legal_mass": float(np.mean([r["twist_active_legal_mass"] for r in late])),
            "late_half_twist_violation_mass": float(np.mean([r["twist_violation_mass"] for r in late])),
            "per_game_twist_legal_mass": [r["twist_active_legal_mass"] for r in rows],
            "per_game_twist_top1_legal": [r["twist_active_top1_legal"] for r in rows],
            "per_game_twist_violation_mass": [r["twist_violation_mass"] for r in rows],
        }

    return {
        "phases": phase_summary,
        "total_dk_norm": float(total_dk),
        "raw_negative_score_count": int(total_neg),
        "diagnostics": engine.diagnostics(),
    }


def run_suite4_rule_shift(
    born_r64: BornQMPSHankelEngine,
    train_sym_games: Sequence[Sequence[int]],
    cipher: SymbolCipher,
    *,
    n_streams: int,
    n_phase1: int,
    n_phase2: int,
    n_phase3: int,
    u8_s4_fit_games: int,
    include_u8: bool,
    u8_root: Path,
    exclude_sq_moves: Optional[set[Tuple[int, ...]]] = None,
) -> Dict[str, Any]:
    """
    Strictly independent multi-stream Suite 4 continual rule-shift benchmark:
      - Generates `n_streams` disjoint 3-phase streams (each disjoint from
        train/val/test AND from all other streams).
      - Re-instantiates fresh matched engines at the start of EVERY independent
        stream so stream-level phase summaries are 100% statistically independent
        exchangeable units for exact 2^{n_streams} paired sign-flip inference!
    """
    phases = ("phase1_standard", "phase2_lock_nw_border", "phase3_reopen_nw_lock_se_border")
    seen: set[Tuple[int, ...]] = set(exclude_sq_moves) if exclude_sq_moves is not None else set()
    streams: List[List[Tuple[str, OthelloGame]]] = []
    for s_idx in range(n_streams):
        st = generate_suite4_rule_shift_stream(
            cipher,
            n_phase1=n_phase1,
            n_phase2=n_phase2,
            n_phase3=n_phase3,
            seed=20269999 + s_idx * 1009,
            exclude_sq_moves=seen,
        )
        for _, g in st:
            seen.add(g.sq_moves)
        streams.append(st)

    model_names = [
        "born_qmps_r64_static",
        "living_born_clr",
        "permanent_blacklist_control",
    ]
    if include_u8:
        model_names.extend(
            [
                "u8_living",
                "u8_frozen_post_train",
                "born64_plus_u8_living",
                "born64_plus_u8_frozen",
            ]
        )

    per_model_streams: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}

    for s_idx, stream in enumerate(streams):
        s4_engines: Dict[str, OthelloEngine] = {
            "born_qmps_r64_static": LivingBornCLREngine(
                born_r64, name="born_qmps_r64_static", frozen_ablation=True
            ),
            "living_born_clr": LivingBornCLREngine(
                born_r64, name="living_born_clr", frozen_ablation=False
            ),
            "permanent_blacklist_control": LivingBornCLREngine(
                born_r64, name="permanent_blacklist_control", permanent_blacklist_ablation=True
            ),
        }
        u8_handles: List[LivingU8OthelloEngine] = []
        if include_u8:
            anc_seed = 246801 + s_idx * 37
            u8_live_s4 = LivingU8OthelloEngine(
                LivingU8Config(
                    u8_root=u8_root,
                    mode="living",
                    max_fit_games=u8_s4_fit_games,
                    cold_cap=96,
                    sink_cap=0,
                    beta=3.0,
                    eta=1.0,
                    coordination=10.0,
                    init_k_grid=900_000_000,
                    anchor_seed=anc_seed,
                    verdict_stride=8,
                ),
                name="u8_living",
            )
            u8_frz_s4 = LivingU8OthelloEngine(
                LivingU8Config(
                    u8_root=u8_root,
                    mode="frozen_post_train",
                    max_fit_games=u8_s4_fit_games,
                    cold_cap=96,
                    sink_cap=0,
                    beta=3.0,
                    eta=1.0,
                    coordination=10.0,
                    init_k_grid=900_000_000,
                    anchor_seed=anc_seed,
                    verdict_stride=8,
                ),
                name="u8_frozen_post_train",
            )
            u8_live_comb = LivingU8OthelloEngine(
                LivingU8Config(
                    u8_root=u8_root,
                    mode="living",
                    max_fit_games=u8_s4_fit_games,
                    cold_cap=96,
                    sink_cap=0,
                    beta=3.0,
                    eta=1.0,
                    coordination=10.0,
                    init_k_grid=900_000_000,
                    anchor_seed=anc_seed,
                    verdict_stride=8,
                ),
                name="u8_living_comb",
            )
            u8_frz_comb = LivingU8OthelloEngine(
                LivingU8Config(
                    u8_root=u8_root,
                    mode="frozen_post_train",
                    max_fit_games=u8_s4_fit_games,
                    cold_cap=96,
                    sink_cap=0,
                    beta=3.0,
                    eta=1.0,
                    coordination=10.0,
                    init_k_grid=900_000_000,
                    anchor_seed=anc_seed,
                    verdict_stride=8,
                ),
                name="u8_frozen_comb",
            )
            for u in (u8_live_s4, u8_frz_s4, u8_live_comb, u8_frz_comb):
                u.fit_transcripts(train_sym_games)
                u8_handles.append(u)

            s4_engines["u8_living"] = u8_live_s4
            s4_engines["u8_frozen_post_train"] = u8_frz_s4
            s4_engines["born64_plus_u8_living"] = BornPlusU8Engine(
                born_r64, u8_live_comb, name="born64_plus_u8_living"
            )
            s4_engines["born64_plus_u8_frozen"] = BornPlusU8Engine(
                born_r64, u8_frz_comb, name="born64_plus_u8_frozen"
            )

        try:
            for name in model_names:
                per_model_streams[name].append(_evaluate_engine_suite4(s4_engines[name], stream))
        finally:
            for u in u8_handles:
                u.close()

    # Aggregate strictly across the `n_streams` independent streams
    model_res: Dict[str, Any] = {}
    for name in model_names:
        s_runs = per_model_streams[name]
        agg_phases: Dict[str, Any] = {}
        for ph in phases:
            p_runs = [r["phases"][ph] for r in s_runs]
            agg_phases[ph] = {
                "n_streams": int(n_streams),
                "n_games_per_stream": int(p_runs[0]["n_games"]),
                "all_top1_legal": float(np.mean([p["all_top1_legal"] for p in p_runs])),
                "all_legal_mass": float(np.mean([p["all_legal_mass"] for p in p_runs])),
                "all_mean_nll": float(np.mean([p["all_mean_nll"] for p in p_runs])),
                "twist_active_top1_legal": float(np.mean([p["twist_active_top1_legal"] for p in p_runs])),
                "twist_active_legal_mass": float(np.mean([p["twist_active_legal_mass"] for p in p_runs])),
                "twist_violation_mass": float(np.mean([p["twist_violation_mass"] for p in p_runs])),
                "late_half_twist_top1_legal": float(np.mean([p["late_half_twist_top1_legal"] for p in p_runs])),
                "late_half_twist_legal_mass": float(np.mean([p["late_half_twist_legal_mass"] for p in p_runs])),
                "late_half_twist_violation_mass": float(np.mean([p["late_half_twist_violation_mass"] for p in p_runs])),
                "per_stream_twist_legal_mass": [float(p["twist_active_legal_mass"]) for p in p_runs],
                "per_stream_late_twist_legal_mass": [float(p["late_half_twist_legal_mass"]) for p in p_runs],
                "per_stream_twist_violation_mass": [float(p["twist_violation_mass"]) for p in p_runs],
            }
        model_res[name] = {
            "phases": agg_phases,
            "mean_total_dk_norm": float(np.mean([r["total_dk_norm"] for r in s_runs])),
            "raw_negative_score_count": int(sum(r["raw_negative_score_count"] for r in s_runs)),
            "stream_diagnostics": [r["diagnostics"] for r in s_runs],
        }

    # Exact paired sign-flip Holm tests strictly across INDEPENDENT streams (`2^n_streams`)
    # on post-adaptation late-half twist-active legal mass (full-phase metrics also archived!)
    raw_tests: Dict[str, Dict[str, Any]] = {}
    def _s4_pair(key: str, a: str, b: str, phase: str) -> None:
        if a not in model_res or b not in model_res:
            return
        va = np.asarray(model_res[a]["phases"][phase]["per_stream_late_twist_legal_mass"], dtype=np.float64)
        vb = np.asarray(model_res[b]["phases"][phase]["per_stream_late_twist_legal_mass"], dtype=np.float64)
        raw_tests[key] = paired_sign_flip_pvalue(va - vb, max_exact_n=12, seed=400 + len(raw_tests))

    _s4_pair("S4_H1_p2_clr_vs_static", "living_born_clr", "born_qmps_r64_static", "phase2_lock_nw_border")
    _s4_pair("S4_H1_p3_clr_vs_static", "living_born_clr", "born_qmps_r64_static", "phase3_reopen_nw_lock_se_border")
    _s4_pair("S4_H2_p3_clr_vs_blacklist", "living_born_clr", "permanent_blacklist_control", "phase3_reopen_nw_lock_se_border")
    if include_u8:
        _s4_pair("S4_H3_p2_u8_live_vs_frz", "u8_living", "u8_frozen_post_train", "phase2_lock_nw_border")
        _s4_pair("S4_H3_p3_u8_live_vs_frz", "u8_living", "u8_frozen_post_train", "phase3_reopen_nw_lock_se_border")
        _s4_pair("S4_H4_p2_comb_live_vs_frz", "born64_plus_u8_living", "born64_plus_u8_frozen", "phase2_lock_nw_border")
        _s4_pair("S4_H4_p3_comb_live_vs_frz", "born64_plus_u8_living", "born64_plus_u8_frozen", "phase3_reopen_nw_lock_se_border")

    return {
        "stream_config": {
            "n_independent_streams": int(n_streams),
            "n_phase1_standard": int(n_phase1),
            "n_phase2_lock_nw_border": int(n_phase2),
            "n_phase3_reopen_nw_lock_se_border": int(n_phase3),
            "u8_s4_fit_games": int(u8_s4_fit_games),
        },
        "models": model_res,
        "paired_tests": apply_holm_bonferroni(raw_tests, alpha=0.05),
    }


# --------------------------------------------------------------------------- #
# Main Orchestrator
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BenchmarkPreset:
    mode: str
    n_train: int
    n_val: int
    n_test: int
    u8_fit_games: int
    s1_n_perm: int
    s3_cases_per_game: int
    s4_n_streams: int
    s4_p1: int
    s4_p2: int
    s4_p3: int
    u8_s4_fit_games: int


PRESETS: Dict[str, BenchmarkPreset] = {
    "smoke": BenchmarkPreset(
        mode="smoke",
        n_train=300,
        n_val=30,
        n_test=20,
        u8_fit_games=4,
        s1_n_perm=200,
        s3_cases_per_game=3,
        s4_n_streams=2,
        s4_p1=1,
        s4_p2=3,
        s4_p3=3,
        u8_s4_fit_games=2,
    ),
    "confirmatory": BenchmarkPreset(
        mode="confirmatory",
        n_train=2000,
        n_val=150,
        n_test=80,
        u8_fit_games=12,
        s1_n_perm=1000,
        s3_cases_per_game=4,
        s4_n_streams=8,
        s4_p1=1,
        s4_p2=5,
        s4_p3=5,
        u8_s4_fit_games=4,
    ),
}


def run_benchmark(
    *,
    mode: str = "smoke",
    seed: int = 20261224,
    include_u8: bool = True,
    u8_root: Path = DEFAULT_U8_ROOT,
) -> Dict[str, Any]:
    _require(mode in PRESETS, f"Unknown mode: {mode}")
    preset = PRESETS[mode]
    t_start = time.perf_counter()

    bundle_sha, file_shas = compute_pre_run_bundle_sha256()
    git_prov = get_git_provenance()

    ds: OthelloDataset = generate_othello_dataset(
        n_train=preset.n_train,
        n_val=preset.n_val,
        n_test=preset.n_test,
        seed=seed,
    )
    split_check = ds.verify_disjoint()
    train_sym = [g.sym_moves for g in ds.train_games]

    # Instantiate & fit all Suite 1-3 engines (purely on anonymous train_sym!)
    engines: Dict[str, OthelloEngine] = {
        "uniform": UniformOthelloEngine(),
        "unigram": UnigramOthelloEngine(),
        "pairwise_bigram": PairwiseBigramPPMIEngine(rank=32),
        "classical_wfa_r32": ClassicalWFAEngine(rank=32),
        "classical_wfa_r64": ClassicalWFAEngine(rank=64),
        "born_qmps_r32": BornQMPSHankelEngine(rank=32),
        "born_qmps_r64": BornQMPSHankelEngine(rank=64),
        "born_qmps_r128": BornQMPSHankelEngine(rank=128),
    }
    fit_times: Dict[str, float] = {}
    for name, eng in engines.items():
        t0 = time.perf_counter()
        eng.fit_transcripts(train_sym, vocab_size=NUM_PLAYABLE)
        fit_times[name] = float(time.perf_counter() - t0)

    u8_handles: List[LivingU8OthelloEngine] = []
    if include_u8:
        for u8_mode, eng_name in (
            ("living", "u8_living"),
            ("frozen_birth", "u8_frozen_birth"),
            ("shuffled_order", "u8_shuffled_order"),
        ):
            u_eng = LivingU8OthelloEngine(
                LivingU8Config(
                    u8_root=u8_root,
                    mode=u8_mode,
                    max_fit_games=preset.u8_fit_games,
                    cold_cap=512,
                    sink_cap=0,
                    beta=2.0,
                    eta=0.8,
                    coordination=10.0,
                    init_k_grid=900_000_000,
                    ctx_decay=1.0,
                    anchor_seed=133701,
                ),
                name=eng_name,
            )
            t0 = time.perf_counter()
            u_eng.fit_transcripts(train_sym, vocab_size=NUM_PLAYABLE)
            fit_times[eng_name] = float(time.perf_counter() - t0)
            engines[eng_name] = u_eng
            u8_handles.append(u_eng)

        born64 = engines["born_qmps_r64"]
        _require(isinstance(born64, BornQMPSHankelEngine), "born_qmps_r64 type mismatch")
        engines["born64_plus_u8_living"] = BornPlusU8Engine(
            born64, engines["u8_living"], name="born64_plus_u8_living"  # type: ignore[arg-type]
        )
        engines["born64_plus_u8_frozen"] = BornPlusU8Engine(
            born64, engines["u8_frozen_birth"], name="born64_plus_u8_frozen"  # type: ignore[arg-type]
        )

    try:
        suite1 = run_suite1_board_geometry(engines, train_sym, ds.cipher, n_perm=preset.s1_n_perm)
        suite2 = run_suite2_depth_benchmark(engines, ds.test_games)
        suite3 = run_suite3_board_readout_and_counterfactual(
            engines, ds.val_games, ds.test_games, ds.cipher, cases_per_game=preset.s3_cases_per_game
        )
    finally:
        for u in u8_handles:
            u.close()

    born64_ref = engines["born_qmps_r64"]
    _require(isinstance(born64_ref, BornQMPSHankelEngine), "born_qmps_r64 type mismatch")
    all_seen_sq = {g.sq_moves for g in (*ds.train_games, *ds.val_games, *ds.test_games)}
    suite4 = run_suite4_rule_shift(
        born64_ref,
        train_sym,
        ds.cipher,
        n_streams=preset.s4_n_streams,
        n_phase1=preset.s4_p1,
        n_phase2=preset.s4_p2,
        n_phase3=preset.s4_p3,
        u8_s4_fit_games=preset.u8_s4_fit_games,
        include_u8=include_u8,
        u8_root=u8_root,
        exclude_sq_moves=all_seen_sq,
    )

    elapsed = float(time.perf_counter() - t_start)

    # Strict audit gates verifying structural soundness & scientific separation
    s2_models = suite2["models"]
    s1_models = suite1["models"]
    s4_tests = suite4["paired_tests"]
    gates = {
        "disjoint_splits_zero_overlap": (
            split_check["train_val_overlap"] == 0
            and split_check["train_test_overlap"] == 0
            and split_check["val_test_overlap"] == 0
        ),
        "born_qmps_zero_negatives": (
            s2_models["born_qmps_r32"]["raw_negative_score_count"] == 0
            and s2_models["born_qmps_r64"]["raw_negative_score_count"] == 0
            and s2_models["born_qmps_r128"]["raw_negative_score_count"] == 0
        ),
        "classical_wfa_exhibits_negatives": s2_models["classical_wfa_r64"]["raw_negative_score_count"] > 0,
        "suite1_empirical_cca_and_born64_recover_2d_adjacency": (
            s1_models["empirical_hankel_cca_r16"]["adj8_auroc"] > 0.70
            and s1_models["empirical_hankel_cca_r16"]["spearman_neg_dist_2d"] > 0.15
            and s1_models["born_qmps_r64"]["adj8_auroc"] > 0.58
            and s1_models["born_qmps_r64"].get("perm_p_adj8_auroc", 1.0) < 0.05
            and abs(s1_models["shuffled_symbol_null"]["spearman_neg_dist_2d"]) < 0.15
        ),
        "suite2_born64_beats_uniform_lmass": bool(
            suite2["paired_tests"]["born64_vs_uniform_lmass"]["holm_passed"]
        ),
        "suite4_living_clr_beats_static_both_phases": bool(
            s4_tests["S4_H1_p2_clr_vs_static"]["holm_passed"]
            and s4_tests["S4_H1_p3_clr_vs_static"]["holm_passed"]
        ),
        "suite4_living_clr_beats_blacklist_reversal": bool(
            s4_tests["S4_H2_p3_clr_vs_blacklist"]["holm_passed"]
        ),
    }
    if include_u8:
        u8_diag = s2_models["u8_living"]["diagnostics"]
        u8f_diag = s2_models["u8_frozen_birth"]["diagnostics"]
        gates["u8_living_nonzero_motion_and_frozen_zero"] = (
            u8_diag["u8_fit_motion_l1"] > 0
            and u8f_diag["u8_fit_motion_l1"] == 0
            and s2_models["u8_living"]["raw_negative_score_count"] == 0
        )
        gates["u8_living_beats_frozen_and_shuffled_lmass"] = bool(
            suite2["paired_tests"]["u8_living_vs_frozen_lmass"]["holm_passed"]
            and suite2["paired_tests"]["u8_living_vs_shuffled_lmass"]["holm_passed"]
        )

    receipt: Dict[str, Any] = {
        "experiment": "ZN-OTHELLO-01",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "mode": mode,
        "seed": int(seed),
        "cipher_seed": int(ds.cipher.seed),
        "cipher_sha256": ds.cipher.digest(),
        "include_u8": bool(include_u8),
        "u8_expected_build_id": DEFAULT_U8_BUILD_ID if include_u8 else None,
        "provenance": {
            **git_prov,
            "pre_run_bundle_sha256": bundle_sha,
            "file_sha256": file_shas,
        },
        "dataset": split_check,
        "fit_times_sec": fit_times,
        "suite1_board_geometry": suite1,
        "suite2_depth_legality": suite2,
        "suite3_board_readout_and_counterfactual": suite3,
        "suite4_rule_shift_adaptation": suite4,
        "gates": gates,
        "all_core_gates_passed": bool(all(gates.values())),
        "elapsed_sec": elapsed,
    }
    verify_zero_path_leaks(receipt)
    return receipt


def _canonical_json_bytes(payload: Dict[str, Any]) -> bytes:
    """Deterministic canonical JSON excluding wall-clock timing fields for -IB == -IBO parity."""
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _strip_timings(payload: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(payload)
    out["elapsed_sec"] = 0.0
    out["fit_times_sec"] = {k: 0.0 for k in payload.get("fit_times_sec", {})}
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ZN-OTHELLO-01 Pure-Physics Othello Benchmark")
    parser.add_argument("--mode", choices=("smoke", "confirmatory"), default="smoke")
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--skip-u8", action="store_true", help="Skip frozen U8 adapter (fast dry smoke only)")
    parser.add_argument("--u8-root", type=Path, default=DEFAULT_U8_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--deterministic-json", action="store_true", help="Zero wall-clock timing fields for byte-exact replay checks")
    parser.add_argument("--require-clean-git", action="store_true", help="Fail closed if Git working tree is dirty")
    args = parser.parse_args(argv)

    if args.require_clean_git:
        gp = get_git_provenance()
        _require(not bool(gp["dirty"]), "Dirty Git working tree refused under --require-clean-git")

    receipt = run_benchmark(
        mode=args.mode,
        seed=args.seed,
        include_u8=not args.skip_u8,
        u8_root=args.u8_root,
    )
    if args.deterministic_json:
        receipt = _strip_timings(receipt)

    raw_bytes = _canonical_json_bytes(receipt)
    verify_zero_path_leaks(raw_bytes.decode("utf-8"))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(raw_bytes)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        sidecar = args.output.with_suffix(args.output.suffix + ".sha256")
        sidecar.write_text(f"{sha}  {args.output.name}\n", encoding="utf-8")
        print(f"Wrote {args.output.name} (sha256={sha})")

    # Concise human-readable console summary
    s1 = receipt["suite1_board_geometry"]["models"]
    s2 = receipt["suite2_depth_legality"]["models"]
    s3 = receipt["suite3_board_readout_and_counterfactual"]
    s4 = receipt["suite4_rule_shift_adaptation"]["models"]

    print(f"\n=== ZN-OTHELLO-01 ({args.mode}, seed={args.seed}, elapsed={receipt['elapsed_sec']:.1f}s) ===")
    print("Suite 1 — 2D Board Geometry (Zero Coordinates):")
    for m in (
        "pairwise_bigram",
        "empirical_hankel_cca_r16",
        "classical_wfa_r64",
        "born_qmps_r32",
        "born_qmps_r64",
        "born_qmps_r128",
        "born_qmps_r64_kraus_ops",
        "u8_living",
        "u8_frozen_birth",
        "shuffled_symbol_null",
    ):
        if m in s1:
            r = s1[m]
            print(f"  {m:25s}: rho={r['spearman_neg_dist_2d']:+.3f}, adj8_AUC={r['adj8_auroc']:.3f}, exact_collin_AUC={r['exact_matched_dist_collinear_auroc']:.3f} (gap={r['exact_matched_dist_collinear_gap']:+.4f}), CV5_R2={r['cv5_coord_r2']:+.3f}")

    print("Suite 2 — Depth Legality (all 1-55 | Open 1-12 | Mid 13-36 | End 37-55):")
    for m, r in s2.items():
        b_all = r["bins"]["all_1_55"]
        b_op = r["bins"]["opening_1_12"]
        b_md = r["bins"]["midgame_13_36"]
        b_en = r["bins"]["endgame_37_55"]
        print(
            f"  {m:22s}: top1={b_all['top1_legal']*100:5.1f}% (O:{b_op['top1_legal']*100:4.1f}% M:{b_md['top1_legal']*100:4.1f}% E:{b_en['top1_legal']*100:4.1f}%), "
            f"lmass={b_all['legal_mass']*100:4.1f}%, PPL={b_all['perplexity']:5.2f}, neg={r['raw_negative_score_count']}"
        )

    print("Suite 3 — Board Readout (all 1-55: 3cls | occ | col@occ | ctr4) & Counterfactual:")
    for m, bins in s3["linear_board_readout"].items():
        ba = bins["all_1_55"]
        print(
            f"  {m:22s}: 3cls={ba['playable60_3class_bal_acc']*100:5.1f}%, "
            f"occ={ba['playable60_occupied_vs_empty_bal_acc']*100:5.1f}%, "
            f"col@occ={ba['playable60_own_vs_opp_on_occupied_bal_acc']*100:5.1f}%, "
            f"ctr4={ba['center4_own_vs_opp_bal_acc']*100:5.1f}%"
        )
    for m, cf in s3["counterfactual_square_flip"].items():
        print(
            f"  CF {m:32s}: n_g={cf['n_games']}, zero_TV={cf['zero_intervention_max_tv']:.4f}, targ={cf['targeted_mean_cf_shift']:+.5f} vs wrong={cf['wrong_square_mean_cf_shift']:+.5f} (p={cf['vs_wrong_square']['p_raw']:.4f}) vs rand={cf['random_dir_mean_cf_shift']:+.5f} (p={cf['vs_random_dir']['p_raw']:.4f})"
        )

    print("Suite 4 — Unannounced Rule-Shift (P2 lock_nw lmass/viol | P3 reopen_nw_lock_se lmass/viol):")
    for m, r in s4.items():
        p2 = r["phases"]["phase2_lock_nw_border"]
        p3 = r["phases"]["phase3_reopen_nw_lock_se_border"]
        print(
            f"  {m:26s}: P2 lmass={p2['twist_active_legal_mass']*100:4.1f}% (late={p2['late_half_twist_legal_mass']*100:4.1f}%, viol={p2['late_half_twist_violation_mass']*100:4.1f}%, top1={p2['late_half_twist_top1_legal']*100:4.1f}%) | "
            f"P3 lmass={p3['twist_active_legal_mass']*100:4.1f}% (late={p3['late_half_twist_legal_mass']*100:4.1f}%, viol={p3['late_half_twist_violation_mass']*100:4.1f}%, top1={p3['late_half_twist_top1_legal']*100:4.1f}%)"
        )
    print("Gates:", json.dumps(receipt["gates"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

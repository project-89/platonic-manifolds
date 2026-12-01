#!/usr/bin/env python3
"""
Pillar 1: True `R_super`-Applied Associative NPD Super-Node Folding (Wave 12 Theorems 4 & 5).

Directly closes `d425` Fable R1 M2/D10 and Fable R1 P1-1 / P1-2:
  - Controlled synthetic multi-clause grammar (anonymous integer vocabulary V = 49, zero token
    strings, zero parse trees, zero neural nets, zero backpropagation).
  - Transparent synthetic scope: input token vectors equal the generator's unit embeddings
    (also used as the decode codebook), Depth-0 and Depth-1 corpora are provided separately for
    calibration, cluster count k = 7 matches the 7 Depth-0 syntactic classes, and atomic clauses
    have 4-token spans discovered from Depth-1 calibration.
  - Compares FIVE analytical arms across `n = 20` fresh disjoint seeds (`42711..42730`) on
    zero-shot Depth-2 & Depth-3 nested mixed SRC/ORC sentences using strictly unseen nouns (20..31):
      1. `npd_r_super_applied`           : Applies composed R_super in O(48) + retains z_super
      2. `npd_span_deletion_with_z_super`: Retains identical z_super, skips R_super (isolates R_super!)
      3. `npd_span_deletion_only`        : Descriptive diagnostic (skips R_super & drops z_super)
      4. `flat_unfolded_gauge`           : Matched O(48) flat transport (compared fairly on outer_joint!)
      5. `abelian_commuting_signed`      : Commuting subgroup Q^T (SO(2)^20 x O(1)^8) Q allowing det=-1
                                           reflections in a fixed Schur/eigenvector heuristic basis Q
                                           (||[R_a,R_b]||_F < 1e-12; basis Q is NOT jointly optimized).
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

_HERE = Path(__file__).resolve()
_PLATONIC_CANDIDATES = [
    _HERE.parents[5] / "coherence-lattice" / "platonic-manifolds",
    _HERE.parents[4] / "coherence-lattice" / "platonic-manifolds",
]
for _cand in _PLATONIC_CANDIDATES:
    if (_cand / "zero_nn").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

from zero_nn import (
    fit_commuting_signed_orthogonal,
    fit_procrustes_orthogonal,
    fold_sequence_with_r_super,
    holm_adjust,
    max_orthogonality_error,
    max_pairwise_commutator,
    real_schur_torus_basis,
    row_l2_normalize,
    solve_sparse_directed_coherence_capital,
)

TAU_STAR_NPD = 0.30320246  # Lean-proven NestedDepth.lean threshold
FRESH_SEEDS_P1 = list(range(42711, 42731))


def exact_wilcoxon_signed_rank_one_sided(diffs: np.ndarray) -> float:
    """Exact 2^n DP one-sided Wilcoxon signed-rank p-value (H1: median > 0)."""
    nz = [float(x) for x in diffs if abs(float(x)) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    abs_vals = sorted((abs(x), i) for i, x in enumerate(nz))
    ranks = [0.0] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(abs_vals[j + 1][0] - abs_vals[i][0]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[abs_vals[k][1]] = avg_r
        i = j + 1
    r2 = [int(round(2.0 * r)) for r in ranks]
    obs_w2 = sum(r2[k] for k in range(m) if nz[k] > 0.0)
    tot = sum(r2)
    dp = [0] * (tot + 1)
    dp[0] = 1
    for rv in r2:
        for s in range(tot, rv - 1, -1):
            dp[s] += dp[s - rv]
    return float(sum(dp[obs_w2:])) / float(1 << m)


def exact_wilcoxon_signed_rank_two_sided(diffs: np.ndarray) -> float:
    p_pos = exact_wilcoxon_signed_rank_one_sided(diffs)
    p_neg = exact_wilcoxon_signed_rank_one_sided(-diffs)
    return min(1.0, 2.0 * min(p_pos, p_neg))


def _build_directed_sppmi(seqs: List[List[int]], vocab_size: int) -> sp.csr_matrix:
    rows: List[int] = []
    cols: List[int] = []
    for seq in seqs:
        for t in range(len(seq) - 1):
            rows.append(int(seq[t]))
            cols.append(int(seq[t + 1]))
    C = sp.coo_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(vocab_size, vocab_size)).tocsr()
    tot = float(C.sum())
    rs = np.asarray(C.sum(axis=1)).ravel()
    cs = np.asarray(C.sum(axis=0)).ravel()
    coo = C.tocoo()
    pmi = np.log(np.maximum(coo.data * tot / np.maximum(rs[coo.row] * cs[coo.col], 1e-12), 1e-12))
    keep = pmi > 0.0
    return sp.csr_matrix((pmi[keep], (coo.row[keep], coo.col[keep])), shape=(vocab_size, vocab_size))


def _unsupervised_spherical_clusters(U: np.ndarray, W: np.ndarray, n_clusters: int) -> np.ndarray:
    """Pure spherical Lloyd clustering on [U_out || W_in] (zero POS/semantic labels)."""
    X = row_l2_normalize(np.hstack([U.astype(np.float64), W.astype(np.float64)]))
    V = X.shape[0]
    first = int(np.argmax(np.linalg.norm(X, axis=1)))
    centers = [X[first].copy()]
    for _ in range(1, n_clusters):
        C_mat = np.vstack(centers)
        nxt = int(np.argmin(np.max(X @ C_mat.T, axis=1)))
        centers.append(X[nxt].copy())
    C_mat = np.vstack(centers)
    assign = np.zeros(V, dtype=np.int64)
    for _ in range(30):
        assign = np.argmax(X @ C_mat.T, axis=1)
        changed = False
        for c in range(n_clusters):
            m = assign == c
            if np.any(m):
                nc = row_l2_normalize(np.mean(X[m], axis=0))
                if float(np.linalg.norm(nc - C_mat[c])) > 1e-10:
                    changed = True
                C_mat[c] = nc
        if not changed:
            break
    return assign


def _transport_seq(toks: List[int], ops: List[int], Z_tok: np.ndarray, R_ops: np.ndarray) -> np.ndarray:
    D = Z_tok.shape[1]
    h = np.zeros(D, dtype=np.float64)
    for tok, op in zip(toks, ops):
        h = (h + Z_tok[tok]) @ R_ops[op]
    return h


def _fit_gauss_seidel_gauge(
    cal_data: List[Tuple[List[int], List[int], np.ndarray]],
    Z_tok: np.ndarray,
    n_ops: int,
    *,
    abelian_signed: bool = False,
    n_sign_axes: int = 8,
    n_sweeps: int = 28,
    init_seed: int = 0,
    Q_ab_init: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Backtracking Gauss-Seidel Alternating Closed-Form Procrustes maximizing
    MotherSpine alignment J(R) = (1/N) sum_s <h_T(s; R), y_s> (zero backprop, zero SGD).

    When `abelian_signed=True`, restricts all operators to the commuting signed orthogonal
    subgroup Q^T (SO(2)^m x O(1)^s) Q subset O(D) allowing det = -1 reflections in the fixed
    supplied basis Q_ab (basis Q_ab is held fixed during Gauss-Seidel sweeps).
    """
    rng = np.random.default_rng(int(init_seed))
    D = Z_tok.shape[1]
    if abelian_signed:
        Q_ab = Q_ab_init.copy() if Q_ab_init is not None else real_schur_torus_basis(
            fit_procrustes_orthogonal(rng.standard_normal((D, D)))
        )
        R_ops = np.stack([
            fit_commuting_signed_orthogonal(
                np.eye(D) + 0.25 * rng.standard_normal((D, D)), Q_basis=Q_ab, n_sign_axes=n_sign_axes
            )
            for _ in range(n_ops)
        ])
    else:
        Q_ab = None
        R_ops = np.stack([fit_procrustes_orthogonal(np.eye(D) + 0.25 * rng.standard_normal((D, D))) for _ in range(n_ops)])

    def _objective(R_cur: np.ndarray) -> float:
        s = 0.0
        for toks, ops, y in cal_data:
            s += float(np.dot(_transport_seq(toks, ops, Z_tok, R_cur), y))
        return s / float(max(len(cal_data), 1))

    init_obj = _objective(R_ops)
    cur_obj = init_obj
    n_f = float(max(len(cal_data), 1))
    updates_accepted = 0

    for _sw in range(int(n_sweeps)):
        for k in range(n_ops):
            M_k = np.zeros((D, D), dtype=np.float64)
            hit = False
            for toks, ops, y in cal_data:
                if k not in ops:
                    continue
                hit = True
                L = len(toks)
                u_buf = np.zeros((L, D), dtype=np.float64)
                h = np.zeros(D, dtype=np.float64)
                for t in range(L):
                    u_buf[t] = h + Z_tok[toks[t]]
                    h = u_buf[t] @ R_ops[ops[t]]
                b = y.copy()
                for t in range(L - 1, -1, -1):
                    if ops[t] == k:
                        M_k += np.outer(u_buf[t], b)
                    b = b @ R_ops[ops[t]].T
            if not hit or float(np.linalg.norm(M_k, ord="fro")) < 1e-12:
                continue

            for damp in (0.0, 0.25, 1.0, 4.0, 16.0):
                M_try = M_k + (damp * n_f) * R_ops[k]
                if abelian_signed:
                    Rk_cand = fit_commuting_signed_orthogonal(M_try, Q_basis=Q_ab, n_sign_axes=n_sign_axes)
                else:
                    Rk_cand = fit_procrustes_orthogonal(M_try)
                R_old = R_ops[k]
                R_ops[k] = Rk_cand
                cand_obj = _objective(R_ops)
                if cand_obj >= cur_obj - 1e-12:
                    if cand_obj > cur_obj + 1e-12:
                        updates_accepted += 1
                    cur_obj = cand_obj
                    break
                R_ops[k] = R_old

    return {
        "R_ops": R_ops,
        "Q_ab": Q_ab,
        "init_obj": init_obj,
        "final_obj": cur_obj,
        "obj_gain": cur_obj - init_obj,
        "updates_accepted": updates_accepted,
        "max_orth_err": max_orthogonality_error(R_ops),
        "max_commutator": max_pairwise_commutator(R_ops, max_pairs_n=n_ops),
    }


def _calibrate_min_span_len_from_d1(
    d1_seqs: List[List[int]],
    d1_only_openers: set[int],
    U_d0: np.ndarray,
    W_d0: np.ndarray,
    tau_bridge: float = TAU_STAR_NPD,
) -> int:
    lens: List[int] = []
    for toks in d1_seqs:
        ops = [i for i, t in enumerate(toks) if t in d1_only_openers]
        if len(ops) != 1 or ops[0] == 0:
            continue
        i = ops[0]
        left_tok = toks[i - 1]
        for j in range(i + 1, min(len(toks) - 2, i + 8)):
            right_tok = toks[j + 1]
            right_next = toks[j + 2]
            if right_tok in d1_only_openers or right_next in d1_only_openers:
                continue
            if float(np.dot(U_d0[left_tok], W_d0[right_tok])) >= tau_bridge and float(
                np.dot(U_d0[right_tok], W_d0[right_next])
            ) >= tau_bridge:
                lens.append(j - i + 1)
                break
    if not lens:
        return 4
    return int(Counter(lens).most_common(1)[0][0])


def _peel_nested_clauses_unsupervised(
    toks: List[int],
    d1_only_openers: set[int],
    U_d0: np.ndarray,
    W_d0: np.ndarray,
    *,
    min_span_len: int = 4,
    tau_bridge: float = TAU_STAR_NPD,
) -> Dict[str, Any]:
    cur_toks = list(toks)
    attached_after: List[List[Tuple[int, int]]] = [[] for _ in range(len(cur_toks))]
    clauses: List[Dict[str, Any]] = []

    for _lvl in range(8):
        opener_positions = [i for i, t in enumerate(cur_toks) if t in d1_only_openers]
        if not opener_positions:
            break
        i = opener_positions[-1]
        if i == 0:
            break
        left_tok = cur_toks[i - 1]
        best_j = -1
        for j in range(i + max(1, int(min_span_len) - 1), min(len(cur_toks) - 1, i + 8)):
            right_tok = cur_toks[j + 1]
            if right_tok in d1_only_openers:
                continue
            if float(np.dot(U_d0[left_tok], W_d0[right_tok])) >= tau_bridge:
                best_j = j
                break
        if best_j < 0:
            break

        child_openers: List[Tuple[int, int]] = []
        for p in range(i, best_j + 1):
            child_openers.extend(attached_after[p])

        rec_idx = len(clauses)
        clauses.append({
            "opener_tok": int(cur_toks[i]),
            "head_noun_tok": int(left_tok),
            "span_toks": list(cur_toks[i : best_j + 1]),
            "child_openers": [op for op, _ in child_openers],
            "all_openers_in_subtree": [int(cur_toks[i])] + [op for op, _ in child_openers],
        })
        attached_after[i - 1].append((int(cur_toks[i]), rec_idx))
        attached_after[i - 1].extend(child_openers)

        del cur_toks[i : best_j + 1]
        del attached_after[i : best_j + 1]

    top_sites: List[Tuple[int, List[int]]] = []
    for pos, lst in enumerate(attached_after):
        if lst:
            top_sites.append((pos, [op for op, _ in lst]))

    return {
        "skeleton": cur_toks,
        "top_sites": top_sites,
        "clauses": clauses,
        "npd_depth": len(clauses),
    }


def eval_pillar1_single_seed(seed: int) -> Dict[str, Any]:
    """Run one complete seed of Pillar 1 with fair non-tautological contrasts & signed commuting Abelian control."""
    rng = np.random.default_rng(int(seed) * 1000 + 101)
    N_n = 32
    N_cal_rc = 20
    N_v = 8
    d_e = 8
    D = 6 * d_e  # 48D: [MainAgent, MainPat, OuterPolarity, EmbAgent, EmbPat, OrthogonalSink]
    N_SIGN_AXES = 8  # Commuting signed subgroup SO(2)^20 x O(1)^8 allows det=-1 reflections!

    DET = N_n + N_v           # 40
    REL_POS = DET + 1         # 41
    REL_NEG = DET + 2         # 42
    PREP0 = DET + 3           # 43..45
    N_prep = 3
    COMMA = PREP0 + N_prep    # 46
    BOS = COMMA + 1           # 47
    PERIOD = BOS + 1          # 48
    V_tot = PERIOD + 1        # 49

    Q_role = fit_procrustes_orthogonal(rng.standard_normal((D, D)))
    Q_in = fit_procrustes_orthogonal(rng.standard_normal((D, D)))
    P_slot = [Q_role[k * d_e : (k + 1) * d_e, :] for k in range(6)]
    P_in_noun = Q_in[:d_e, :]
    P_in_pol = Q_in[d_e : 2 * d_e, :]

    E_base = row_l2_normalize(rng.standard_normal((N_n, d_e)))
    p_pol = row_l2_normalize(rng.standard_normal(d_e))

    Z_tok = np.zeros((V_tot, D), dtype=np.float64)
    Z_tok[:N_n] = E_base @ P_in_noun
    Z_tok[BOS] = p_pol @ P_in_pol

    def _prefix(noun_pool: np.ndarray) -> Tuple[List[int], int]:
        if rng.random() >= 0.55:
            return [], -1
        fn = int(rng.choice(noun_pool))
        pr = int(PREP0 + rng.integers(0, N_prep))
        return [pr, DET, fn, COMMA], fn

    def _build_rc(
        depth: int,
        head_noun: int,
        noun_pool: np.ndarray,
        used: set[int],
    ) -> Tuple[List[int], int, List[Dict[str, Any]]]:
        avail = [int(x) for x in noun_pool if int(x) not in used]
        b = int(rng.choice(avail))
        used.add(b)
        v = int(N_n + rng.integers(0, N_v))
        is_orc = bool(rng.random() < 0.50)
        is_neg = bool(rng.random() < 0.50)
        rel_tok = REL_NEG if is_neg else REL_POS
        sub_toks: List[int] = []
        sub_neg = 0
        sub_truths: List[Dict[str, Any]] = []
        if depth > 1:
            sub_toks, sub_neg, sub_truths = _build_rc(depth - 1, b, noun_pool, used)
        if is_orc:
            rc_toks = [rel_tok, DET, b] + sub_toks + [v]
            emb_agent, emb_pat = b, head_noun
        else:
            rc_toks = [rel_tok, v, DET, b] + sub_toks
            emb_agent, emb_pat = head_noun, b

        y_inner = (E_base[emb_agent] @ P_slot[3] + E_base[emb_pat] @ P_slot[4]) / math.sqrt(2.0)
        this_truth = {
            "head": head_noun,
            "emb_agent": emb_agent,
            "emb_pat": emb_pat,
            "is_orc": is_orc,
            "is_neg": is_neg,
            "y_inner": y_inner,
        }
        return rc_toks, (int(is_neg) + sub_neg), (sub_truths + [this_truth])

    def _make_ex(depth: int, noun_pool: np.ndarray, *, intransitive: bool = False) -> Dict[str, Any]:
        used: set[int] = set()
        pref, fn = _prefix(noun_pool)
        if fn >= 0:
            used.add(fn)
        avail = [int(x) for x in noun_pool if int(x) not in used]
        a, obj = rng.choice(avail, size=2, replace=False)
        a, obj = int(a), int(obj)
        used.add(a)
        used.add(obj)
        v0 = int(N_n + rng.integers(0, N_v))
        if depth >= 1:
            rc, n_neg, inner_truths = _build_rc(depth, a, noun_pool, used)
        else:
            rc, n_neg, inner_truths = [], 0, []
        pol = -1.0 if (n_neg % 2 == 1) else 1.0
        if intransitive and depth == 0:
            toks = [BOS] + pref + [DET, a, v0, PERIOD]
            y_outer = (E_base[a] @ P_slot[0] + (pol * p_pol) @ P_slot[2]) / math.sqrt(2.0)
            obj_out = -1
        else:
            toks = [BOS] + pref + [DET, a] + rc + [v0, DET, obj, PERIOD]
            y_outer = (
                E_base[a] @ P_slot[0]
                + E_base[obj] @ P_slot[1]
                + (pol * p_pol) @ P_slot[2]
            ) / math.sqrt(3.0)
            obj_out = obj
        return {
            "toks": toks,
            "y_outer": y_outer,
            "main_agent": a,
            "main_pat": obj_out,
            "outer_pol": int(pol),
            "n_neg_clauses": int(n_neg),
            "inner_truths": inner_truths,
            "depth": int(depth),
        }

    # STRICTLY DEPTH-0 & DEPTH-1 CALIBRATION ONLY (unseen nouns 20..31 NEVER appear in any relative clause!)
    all_nouns = np.arange(N_n)
    cal_rc_nouns = np.arange(N_cal_rc)
    unseen_rc_nouns = np.arange(N_cal_rc, N_n)

    cal_d0_all = [_make_ex(0, all_nouns, intransitive=(i % 3 == 0)) for i in range(600)]
    cal_d0_trans = [ex for ex in cal_d0_all if ex["main_pat"] >= 0]
    cal_d1 = [_make_ex(1, cal_rc_nouns) for _ in range(440)]
    cal_all = cal_d0_all + cal_d1

    M_d0 = _build_directed_sppmi([ex["toks"] for ex in cal_d0_all], V_tot)
    M_all = _build_directed_sppmi([ex["toks"] for ex in cal_all], V_tot)
    _, bath_d0 = solve_sparse_directed_coherence_capital(M_d0, dim=16, p=0.5, steps=60, inner_steps=2, seed=int(seed) * 10 + 1)
    U_d0 = bath_d0.U_out.astype(np.float64)
    W_d0 = bath_d0.W_in.astype(np.float64)

    deg_d0 = np.asarray(M_d0.sum(axis=1)).ravel() + np.asarray(M_d0.sum(axis=0)).ravel()
    deg_all = np.asarray(M_all.sum(axis=1)).ravel() + np.asarray(M_all.sum(axis=0)).ravel()
    d1_only_openers = {int(t) for t in range(V_tot) if deg_d0[t] == 0.0 and deg_all[t] > 0.0}
    cal_min_span_len = _calibrate_min_span_len_from_d1([ex["toks"] for ex in cal_d1], d1_only_openers, U_d0, W_d0)

    H_out_d0 = row_l2_normalize((M_d0 @ bath_d0.W_in).astype(np.float64))
    H_in_d0 = row_l2_normalize((M_d0.T @ bath_d0.U_out).astype(np.float64))
    act_d0 = np.flatnonzero(bath_d0.active_mask)
    op_assign = np.full(V_tot, 7, dtype=np.int64)
    op_assign[act_d0] = _unsupervised_spherical_clusters(H_out_d0[act_d0], H_in_d0[act_d0], n_clusters=7)
    n_ops = 8

    true_cls = np.array([0] * N_n + [1] * N_v + [2, 3, 3, 4, 4, 4, 5, 6, 7], dtype=np.int64)
    purity = sum(
        int(Counter(true_cls[op_assign == c].tolist()).most_common(1)[0][1])
        for c in range(n_ops)
        if np.any(op_assign == c)
    ) / float(V_tot)

    op_assign_flat = op_assign.copy()
    next_op_flat = n_ops
    for op_tok in sorted(d1_only_openers):
        op_assign_flat[op_tok] = next_op_flat
        next_op_flat += 1
    n_ops_flat = next_op_flat

    # 1. Fit outer Depth-0 gauge operators (Non-Abelian O(48))
    cal_d0_data = [(ex["toks"], [int(op_assign[t]) for t in ex["toks"]], ex["y_outer"]) for ex in cal_d0_trans]
    fit_out_nonab = _fit_gauss_seidel_gauge(cal_d0_data, Z_tok, n_ops, abelian_signed=False, n_sweeps=30, init_seed=seed * 10 + 3)
    R_out_nonab = fit_out_nonab["R_ops"]

    # Helper to gather Depth-1 (h_before, h_needed) pairs by opener token for closed-form R_locked fit
    def _gather_d1_clause_pairs(R_outer: np.ndarray) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        raw_p: Dict[int, Tuple[List[np.ndarray], List[np.ndarray]]] = {}
        for ex in cal_d1:
            peel = _peel_nested_clauses_unsupervised(ex["toks"], d1_only_openers, U_d0, W_d0, min_span_len=cal_min_span_len)
            if peel["npd_depth"] != 1 or len(peel["top_sites"]) != 1:
                continue
            site_pos, op_chain = peel["top_sites"][0]
            op_tok = int(op_chain[0])
            skel = peel["skeleton"]
            sk_ops = [int(op_assign[t]) for t in skel]
            h_before = _transport_seq(skel[: site_pos + 1], sk_ops[: site_pos + 1], Z_tok, R_outer)
            R_tail = np.eye(D, dtype=np.float64)
            z_tail = np.zeros(D, dtype=np.float64)
            for t in range(site_pos + 1, len(skel)):
                Rt = R_outer[sk_ops[t]]
                R_tail = R_tail @ Rt
                z_tail = (z_tail + Z_tok[skel[t]]) @ Rt
            h_needed = (ex["y_outer"] - z_tail) @ R_tail.T
            if op_tok not in raw_p:
                raw_p[op_tok] = ([], [])
            raw_p[op_tok][0].append(h_before)
            raw_p[op_tok][1].append(h_needed)
        return {k: (np.asarray(v[0], dtype=np.float64), np.asarray(v[1], dtype=np.float64)) for k, v in raw_p.items()}

    # 2. Fit Non-Abelian R_locked[opener_tok] in O(48)
    pairs_nonab = _gather_d1_clause_pairs(R_out_nonab)
    R_locked_nonab: Dict[int, np.ndarray] = {}
    for op_tok, (Hb, Hn) in pairs_nonab.items():
        R_locked_nonab[op_tok] = fit_procrustes_orthogonal(Hb.T @ Hn + 25.0 * np.eye(D, dtype=np.float64))

    # 3. Construct a fixed Schur/eigenvector heuristic commuting basis Q_ab for `abelian_commuting_signed`
    #    (SO(2)^20 x O(1)^8) from Depth-0+1 role-supervised targets (basis is fixed, NOT jointly optimized!):
    #    - Last 8 axes (O(1)^8 sign-flip axes) are aligned to the dominant reflection eigen-subspace
    #      of the Depth-1 opener difference matrix (so commuting reflections CAN represent det=-1 negation!)
    #    - First 40 axes (SO(2)^20 rotation blocks) are aligned to the Depth-0 Real-Schur frame!
    U_d0_a = np.array([Z_tok[ex["main_agent"]] for ex in cal_d0_trans], dtype=np.float64)
    U_d0_o = np.array([Z_tok[ex["main_pat"]] for ex in cal_d0_trans], dtype=np.float64)
    Y_d0 = np.array([ex["y_outer"] for ex in cal_d0_trans], dtype=np.float64)
    R_da = fit_procrustes_orthogonal(U_d0_a.T @ Y_d0 + 1e-4 * np.eye(D))
    R_do = fit_procrustes_orthogonal(U_d0_o.T @ Y_d0 + 1e-4 * np.eye(D))
    R_cyc = fit_procrustes_orthogonal(U_d0_a.T @ (U_d0_a @ R_da) + (U_d0_a @ R_da).T @ (U_d0_o @ R_do) + (U_d0_o @ R_do).T @ U_d0_a)
    Q_ab_rot_init = real_schur_torus_basis(R_cyc)

    # Fit outer Abelian operators first in Q_ab_rot_init, then align O(1)^8 sign axes to the Depth-1
    # clause-opener reflection difference so the commuting family has full access to det=-1 negation!
    fit_out_ab_0 = _fit_gauss_seidel_gauge(
        cal_d0_data, Z_tok, n_ops, abelian_signed=True, n_sign_axes=N_SIGN_AXES, n_sweeps=25, init_seed=seed * 10 + 3, Q_ab_init=Q_ab_rot_init
    )
    pairs_ab_0 = _gather_d1_clause_pairs(fit_out_ab_0["R_ops"])
    op_keys = sorted(pairs_ab_0.keys())
    if len(op_keys) >= 2:
        Hb0, Hn0 = pairs_ab_0[op_keys[0]]
        Hb1, Hn1 = pairs_ab_0[op_keys[1]]
        M_diff = (Hb1.T @ Hn1) / float(len(Hb1)) - (Hb0.T @ Hn0) / float(len(Hb0))
        M_sym = 0.5 * (M_diff + M_diff.T)
        evals, evecs = np.linalg.eigh(M_sym)
        order_ev = np.argsort(np.abs(evals))[::-1]
        # Top N_SIGN_AXES eigenvectors go to the O(1)^8 sign-flip slots; remaining 40D orthogonal
        # complement gets Real-Schur rotated for the SO(2)^20 blocks!
        V_sign = evecs[:, order_ev[:N_SIGN_AXES]]  # (D, 8)
        V_comp = evecs[:, order_ev[N_SIGN_AXES:]]  # (D, 40)
        R_cyc_comp = fit_procrustes_orthogonal(V_comp.T @ R_cyc @ V_comp)
        Q_comp = real_schur_torus_basis(R_cyc_comp) @ V_comp.T  # (40, D)
        Q_ab = np.vstack([Q_comp, V_sign.T])  # (D, D) exact orthogonal!
    else:
        Q_ab = Q_ab_rot_init

    fit_out_ab = _fit_gauss_seidel_gauge(
        cal_d0_data, Z_tok, n_ops, abelian_signed=True, n_sign_axes=N_SIGN_AXES, n_sweeps=30, init_seed=seed * 10 + 3, Q_ab_init=Q_ab
    )
    R_out_ab = fit_out_ab["R_ops"]
    pairs_ab = _gather_d1_clause_pairs(R_out_ab)
    # Re-align the 8 sign axes specifically to the final R_out_ab's pre-clause reflection axis (purely Depth-1!)
    if len(pairs_ab) >= 2:
        ok2 = sorted(pairs_ab.keys())
        Hb0, Hn0 = pairs_ab[ok2[0]]
        Hb1, Hn1 = pairs_ab[ok2[1]]
        M_diff2 = (Hb1.T @ Hn1) / float(len(Hb1)) - (Hb0.T @ Hn0) / float(len(Hb0))
        evals2, evecs2 = np.linalg.eigh(0.5 * (M_diff2 + M_diff2.T))
        ord2 = np.argsort(np.abs(evals2))[::-1]
        V_s2 = evecs2[:, ord2[:N_SIGN_AXES]]
        V_c2 = evecs2[:, ord2[N_SIGN_AXES:]]
        Q_ab_locked = np.vstack([V_c2.T, V_s2.T])
    else:
        Q_ab_locked = Q_ab
    R_locked_ab: Dict[int, np.ndarray] = {}
    for op_tok, (Hb, Hn) in pairs_ab.items():
        R_locked_ab[op_tok] = fit_commuting_signed_orthogonal(
            Hb.T @ Hn + 25.0 * np.eye(D, dtype=np.float64), Q_basis=Q_ab_locked, n_sign_axes=N_SIGN_AXES
        )
    # Check exact pairwise commutation of ALL locked Abelian operators (shared Q_ab_locked) & inner ops (shared Q_ab)
    ab_locked_comm = max_pairwise_commutator(np.stack(list(R_locked_ab.values())), max_pairs_n=len(R_locked_ab))

    # 4. Fit inner-clause role binding operators strictly from peeled Depth-1 clauses (SRC + ORC!)
    cal_inner_data: List[Tuple[List[int], List[int], np.ndarray]] = []
    for ex in cal_d1:
        peel = _peel_nested_clauses_unsupervised(ex["toks"], d1_only_openers, U_d0, W_d0, min_span_len=cal_min_span_len)
        if peel["npd_depth"] != 1:
            continue
        cl = peel["clauses"][0]
        inner_seq = [cl["head_noun_tok"]] + cl["span_toks"]
        inner_ops = [int(op_assign[t]) for t in inner_seq]
        cal_inner_data.append((inner_seq, inner_ops, ex["inner_truths"][0]["y_inner"]))

    fit_in_nonab = _fit_gauss_seidel_gauge(cal_inner_data, Z_tok, n_ops, abelian_signed=False, n_sweeps=24, init_seed=seed * 10 + 4)
    fit_in_ab = _fit_gauss_seidel_gauge(
        cal_inner_data, Z_tok, n_ops, abelian_signed=True, n_sign_axes=N_SIGN_AXES, n_sweeps=24, init_seed=seed * 10 + 4, Q_ab_init=Q_ab
    )
    R_in_nonab = fit_in_nonab["R_ops"]
    R_in_ab = fit_in_ab["R_ops"]

    # 5. Fit Unfolded Flat Gauge Baseline (O(48), distinct REL_POS/REL_NEG operators) on Depth-0_trans + Depth-1!
    #    Fit specifically for outer roles + outer polarity (`y_outer`) so it is 100% fairly optimized
    #    for `outer_role_acc`, `outer_polarity_acc`, and `outer_joint_acc` without wasting capacity!
    cal_flat_data: List[Tuple[List[int], List[int], np.ndarray]] = [
        (ex["toks"], [int(op_assign_flat[t]) for t in ex["toks"]], ex["y_outer"])
        for ex in (cal_d0_trans + cal_d1)
    ]
    fit_flat = _fit_gauss_seidel_gauge(cal_flat_data, Z_tok, n_ops_flat, abelian_signed=False, n_sweeps=30, init_seed=seed * 10 + 5)
    R_flat = fit_flat["R_ops"]

    # ZERO-SHOT DEPTH-2 (n=100) & DEPTH-3 (n=100) TEST SETS ON STRICTLY UNSEEN NOUNS (20..31)!
    te_d2 = [_make_ex(2, unseen_rc_nouns) for _ in range(100)]
    te_d3 = [_make_ex(3, unseen_rc_nouns) for _ in range(100)]

    # Wave 12 Thm 5a algebraic associativity check on BOTH cal_d1 AND te_d2 flat sequences (explicitly counting checks!)
    max_assoc_err = 0.0
    n_assoc_checks = 0
    for ex in cal_d1[:20] + te_d2[:20]:
        toks = ex["toks"]
        ops = [int(op_assign_flat[t]) for t in toks]
        X_mat = Z_tok[toks]
        R_seq = R_flat[ops]
        h_flat_ref = _transport_seq(toks, ops, Z_tok, R_flat)
        op_positions = [i for i, t in enumerate(toks) if t in d1_only_openers]
        if op_positions:
            p0 = op_positions[0]
            p1 = min(len(toks) - 2, p0 + 3)
            res_f = fold_sequence_with_r_super(
                X_mat, R_seq, spans=[(p0, p1)],
                r_locked_override=None, apply_r_super=True, inject_super_state=True,
            )
            err = float(np.linalg.norm(res_f.outer_state - h_flat_ref))
            if err > max_assoc_err:
                max_assoc_err = err
            n_assoc_checks += 1

    def _run_npd_arm(
        ex: Dict[str, Any],
        R_outer: np.ndarray,
        R_locked: Dict[int, np.ndarray],
        R_inner: np.ndarray,
        *,
        apply_r_super: bool,
        retain_z_super: bool,
    ) -> Tuple[np.ndarray, List[np.ndarray], float]:
        peel = _peel_nested_clauses_unsupervised(ex["toks"], d1_only_openers, U_d0, W_d0, min_span_len=cal_min_span_len)
        skel = peel["skeleton"]
        site_map = {pos: op_chain for pos, op_chain in peel["top_sites"]}
        aug_X: List[np.ndarray] = []
        aug_R: List[np.ndarray] = []
        spans: List[Tuple[int, int]] = []
        overrides: List[np.ndarray] = []
        for idx_s, tok in enumerate(skel):
            aug_X.append(Z_tok[tok])
            aug_R.append(R_outer[int(op_assign[tok])])
            if idx_s in site_map:
                R_sup = np.eye(D, dtype=np.float64)
                for op_t in site_map[idx_s]:
                    R_sup = R_sup @ R_locked.get(op_t, np.eye(D, dtype=np.float64))
                pos_sup = len(aug_X)
                aug_X.append(np.zeros(D, dtype=np.float64))
                aug_R.append(R_sup)
                spans.append((pos_sup, pos_sup))
                overrides.append(R_sup)

        fold_res = fold_sequence_with_r_super(
            np.asarray(aug_X, dtype=np.float64),
            np.asarray(aug_R, dtype=np.float64),
            spans=spans,
            r_locked_override=overrides,
            apply_r_super=apply_r_super,
            inject_super_state=False,
        )

        z_supers: List[np.ndarray] = []
        if retain_z_super:
            for cl in peel["clauses"]:
                in_seq = [cl["head_noun_tok"]] + cl["span_toks"]
                in_ops = [int(op_assign[t]) for t in in_seq]
                z_supers.append(_transport_seq(in_seq, in_ops, Z_tok, R_inner))
        return fold_res.outer_state, z_supers, fold_res.max_r_super_orth_err

    def _eval_split(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        arms = [
            "npd_r_super_applied",
            "npd_span_deletion_with_z_super",
            "npd_span_deletion_only",
            "flat_unfolded_gauge",
            "abelian_commuting_signed",
        ]
        acc = {
            a: {"outer_role": 0, "outer_pol": 0, "outer_joint": 0, "inner_role": 0, "inner_tot": 0, "joint_all": 0}
            for a in arms
        }
        max_rsup_orth = 0.0
        for ex in examples:
            ma, mp, pol = ex["main_agent"], ex["main_pat"], ex["outer_pol"]
            truths = ex["inner_truths"]

            h_rs, zs_rs, oerr = _run_npd_arm(ex, R_out_nonab, R_locked_nonab, R_in_nonab, apply_r_super=True, retain_z_super=True)
            max_rsup_orth = max(max_rsup_orth, oerr)
            h_del_z, zs_del_z, _ = _run_npd_arm(ex, R_out_nonab, R_locked_nonab, R_in_nonab, apply_r_super=False, retain_z_super=True)
            h_del, _, _ = _run_npd_arm(ex, R_out_nonab, R_locked_nonab, R_in_nonab, apply_r_super=False, retain_z_super=False)
            ops_f = [int(op_assign_flat[t]) for t in ex["toks"]]
            h_fl = _transport_seq(ex["toks"], ops_f, Z_tok, R_flat)
            h_ab, zs_ab, _ = _run_npd_arm(ex, R_out_ab, R_locked_ab, R_in_ab, apply_r_super=True, retain_z_super=True)

            arm_outputs = [
                ("npd_r_super_applied", h_rs, zs_rs),
                ("npd_span_deletion_with_z_super", h_del_z, zs_del_z),
                ("npd_span_deletion_only", h_del, []),
                ("flat_unfolded_gauge", h_fl, []),
                ("abelian_commuting_signed", h_ab, zs_ab),
            ]
            for name, h_out, z_list in arm_outputs:
                ok_ma = int(np.argmax(E_base @ (P_slot[0] @ h_out)) == ma)
                ok_mp = int(np.argmax(E_base @ (P_slot[1] @ h_out)) == mp)
                pol_score = float(np.dot(P_slot[2] @ h_out, p_pol))
                ok_pol = int((pol_score > 0.0 and pol > 0) or (pol_score < 0.0 and pol < 0))
                ok_oj = int(ok_ma and ok_mp and ok_pol)
                acc[name]["outer_role"] += ok_ma + ok_mp
                acc[name]["outer_pol"] += ok_pol
                acc[name]["outer_joint"] += ok_oj

                all_in_ok = True
                for idx_c, tr in enumerate(truths):
                    h_in_use = z_list[idx_c] if idx_c < len(z_list) else h_out
                    ok_ea = int(np.argmax(E_base @ (P_slot[3] @ h_in_use)) == tr["emb_agent"])
                    ok_ep = int(np.argmax(E_base @ (P_slot[4] @ h_in_use)) == tr["emb_pat"])
                    acc[name]["inner_role"] += ok_ea + ok_ep
                    acc[name]["inner_tot"] += 2
                    if not (ok_ea and ok_ep):
                        all_in_ok = False
                if ok_oj and all_in_ok:
                    acc[name]["joint_all"] += 1

        n = float(len(examples))
        out_split: Dict[str, Any] = {"max_r_super_orth_err": float(f"{max_rsup_orth:.3e}")}
        for name in arms:
            st = acc[name]
            out_split[name] = {
                "outer_role_acc": round(st["outer_role"] / (2.0 * n), 6),
                "outer_polarity_acc": round(st["outer_pol"] / n, 6),
                "outer_joint_acc": round(st["outer_joint"] / n, 6),
                "inner_role_acc": round(st["inner_role"] / max(float(st["inner_tot"]), 1.0), 6),
                "joint_all_exact_acc": round(st["joint_all"] / n, 6),
            }
        return out_split

    ev_d2 = _eval_split(te_d2)
    ev_d3 = _eval_split(te_d3)

    r_neg_dist = float(np.linalg.norm(R_locked_nonab.get(REL_NEG, np.eye(D)) - np.eye(D), ord="fro"))
    r_pos_dist = float(np.linalg.norm(R_locked_nonab.get(REL_POS, np.eye(D)) - np.eye(D), ord="fro"))
    ab_neg_det = float(np.linalg.det(R_locked_ab.get(REL_NEG, np.eye(D))))

    return {
        "seed": int(seed),
        "depth2": ev_d2,
        "depth3": ev_d3,
        "invariants": {
            "d1_openers_discovered_exact": bool(d1_only_openers == {REL_POS, REL_NEG}),
            "cal_min_span_len": int(cal_min_span_len),
            "unsupervised_cluster_purity": round(purity, 6),
            "r_locked_neg_dist_from_I": round(r_neg_dist, 4),
            "r_locked_pos_dist_from_I": round(r_pos_dist, 4),
            "abelian_locked_neg_det": round(ab_neg_det, 4),
            "wave12_thm5a_max_assoc_err": float(f"{max_assoc_err:.3e}"),
            "wave12_thm5a_n_checks": int(n_assoc_checks),
            "nonab_step_max_orth_err": float(f"{max(fit_out_nonab['max_orth_err'], fit_in_nonab['max_orth_err']):.3e}"),
            "composed_r_super_max_orth_err": max(ev_d2["max_r_super_orth_err"], ev_d3["max_r_super_orth_err"]),
            "abelian_max_orth_err": float(f"{max(fit_out_ab['max_orth_err'], fit_in_ab['max_orth_err']):.3e}"),
            "nonab_inner_commutator_fro": round(float(fit_in_nonab["max_commutator"]), 4),
            "abelian_inner_commutator_fro": float(f"{fit_in_ab['max_commutator']:.3e}"),
            "abelian_locked_commutator_fro": float(f"{ab_locked_comm:.3e}"),
            "nonab_gs_updates_accepted": int(fit_out_nonab["updates_accepted"] + fit_in_nonab["updates_accepted"]),
            "nonab_gs_mean_obj_gain": round(0.5 * (fit_out_nonab["obj_gain"] + fit_in_nonab["obj_gain"]), 6),
        },
    }


def run_pillar1_20_seeds(seeds: Optional[List[int]] = None, max_workers: int = 6) -> Dict[str, Any]:
    """Run all 20 fresh disjoint seeds and compute fair exact 2^20 DP Wilcoxon + Holm-6 contrasts."""
    use_seeds = FRESH_SEEDS_P1 if seeds is None else list(seeds)
    if max_workers > 1 and len(use_seeds) > 1:
        with ProcessPoolExecutor(max_workers=min(int(max_workers), len(use_seeds))) as ex:
            per_seed = list(ex.map(eval_pillar1_single_seed, use_seeds))
    else:
        per_seed = [eval_pillar1_single_seed(s) for s in use_seeds]

    arms = [
        "npd_r_super_applied",
        "npd_span_deletion_with_z_super",
        "npd_span_deletion_only",
        "flat_unfolded_gauge",
        "abelian_commuting_signed",
    ]
    metrics = ["outer_role_acc", "outer_polarity_acc", "outer_joint_acc", "inner_role_acc", "joint_all_exact_acc"]

    summary: Dict[str, Any] = {"n_seeds": len(use_seeds), "seeds": use_seeds, "depth2": {}, "depth3": {}, "combined": {}}
    for sp_name in ("depth2", "depth3"):
        for a in arms:
            summary[sp_name][a] = {
                m: {
                    "mean": round(float(np.mean([r[sp_name][a][m] for r in per_seed])), 6),
                    "std": round(float(np.std([r[sp_name][a][m] for r in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0, 6),
                }
                for m in metrics
            }
    for a in arms:
        summary["combined"][a] = {}
        for m in metrics:
            vals = [0.5 * (r["depth2"][a][m] + r["depth3"][a][m]) for r in per_seed]
            summary["combined"][a][m] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
            }

    # Six fair, non-by-construction paired contrasts (2-sided exact DP Wilcoxon, Holm-6 adjusted!)
    contrast_specs = [
        ("r_super_vs_span_del_with_z_outer_polarity", "npd_r_super_applied", "npd_span_deletion_with_z_super", "outer_polarity_acc"),
        ("r_super_vs_span_del_with_z_joint_all", "npd_r_super_applied", "npd_span_deletion_with_z_super", "joint_all_exact_acc"),
        ("r_super_vs_span_del_with_z_outer_role", "npd_r_super_applied", "npd_span_deletion_with_z_super", "outer_role_acc"),
        ("r_super_vs_flat_unfolded_outer_joint", "npd_r_super_applied", "flat_unfolded_gauge", "outer_joint_acc"),
        ("r_super_vs_abelian_signed_inner_role", "npd_r_super_applied", "abelian_commuting_signed", "inner_role_acc"),
        ("r_super_vs_abelian_signed_joint_all", "npd_r_super_applied", "abelian_commuting_signed", "joint_all_exact_acc"),
    ]
    raw_ps = []
    contrasts: Dict[str, Any] = {}
    for cid, a1, a2, met in contrast_specs:
        v1 = np.array([0.5 * (r["depth2"][a1][met] + r["depth3"][a1][met]) for r in per_seed])
        v2 = np.array([0.5 * (r["depth2"][a2][met] + r["depth3"][a2][met]) for r in per_seed])
        diff = v1 - v2
        p_2s = exact_wilcoxon_signed_rank_two_sided(diff)
        raw_ps.append(p_2s)
        contrasts[cid] = {
            "delta_mean": round(float(np.mean(diff)), 6),
            "wins": int(np.sum(diff > 1e-12)),
            "ties": int(np.sum(np.abs(diff) <= 1e-12)),
            "losses": int(np.sum(diff < -1e-12)),
            "p_wilcoxon_exact_2s": float(f"{p_2s:.3e}"),
        }
    for (cid, _, _, _), ph in zip(contrast_specs, holm_adjust(raw_ps)):
        contrasts[cid]["p_holm6"] = float(f"{ph:.3e}")

    inv_agg = {
        "all_seeds_openers_discovered_exact": all(r["invariants"]["d1_openers_discovered_exact"] for r in per_seed),
        "mean_unsupervised_cluster_purity": round(float(np.mean([r["invariants"]["unsupervised_cluster_purity"] for r in per_seed])), 6),
        "min_unsupervised_cluster_purity": round(float(np.min([r["invariants"]["unsupervised_cluster_purity"] for r in per_seed])), 6),
        "mean_r_locked_neg_dist_from_I": round(float(np.mean([r["invariants"]["r_locked_neg_dist_from_I"] for r in per_seed])), 4),
        "mean_r_locked_pos_dist_from_I": round(float(np.mean([r["invariants"]["r_locked_pos_dist_from_I"] for r in per_seed])), 4),
        "n_seeds_abelian_neg_det_minus1": int(sum(1 for r in per_seed if r["invariants"]["abelian_locked_neg_det"] < -0.5)),
        "max_wave12_thm5a_assoc_err": float(f"{max(r['invariants']['wave12_thm5a_max_assoc_err'] for r in per_seed):.3e}"),
        "total_wave12_thm5a_checks": int(sum(r["invariants"]["wave12_thm5a_n_checks"] for r in per_seed)),
        "max_nonab_step_orth_err": float(f"{max(r['invariants']['nonab_step_max_orth_err'] for r in per_seed):.3e}"),
        "max_composed_r_super_orth_err": float(f"{max(r['invariants']['composed_r_super_max_orth_err'] for r in per_seed):.3e}"),
        "max_abelian_inner_commutator_fro": float(f"{max(r['invariants']['abelian_inner_commutator_fro'] for r in per_seed):.3e}"),
        "max_abelian_locked_commutator_fro": float(f"{max(r['invariants']['abelian_locked_commutator_fro'] for r in per_seed):.3e}"),
        "mean_nonab_commutator_fro": round(float(np.mean([r["invariants"]["nonab_inner_commutator_fro"] for r in per_seed])), 4),
        "total_nonab_gs_updates_accepted": int(sum(r["invariants"]["nonab_gs_updates_accepted"] for r in per_seed)),
        "mean_nonab_gs_obj_gain": round(float(np.mean([r["invariants"]["nonab_gs_mean_obj_gain"] for r in per_seed])), 6),
    }
    return {
        "summary": summary,
        "paired_contrasts": contrasts,
        "invariants": inv_agg,
        "per_seed": per_seed,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(eval_pillar1_single_seed(42601), indent=2))

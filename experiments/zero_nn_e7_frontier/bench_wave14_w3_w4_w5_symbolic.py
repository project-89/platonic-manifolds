#!/usr/bin/env python3
"""
Wave 14 Empirical Suite — Pillars W3, W4, W5 (Strictly CPU float64, Zero MPS, Zero NNs).

Operationalizes Wave 14 Lean 4 Theorems 3, 4 & 5 (+ Wave 14-A symmetric Mahalanobis rescue,
plus Dual-Model Audit Hostile Attacks #2, #3, #5):
  - Pillar W3-a: Real 50K English Nested Clauses (`CC_dirJW_p0.5`, strictly unseen 40 test
    nouns & 16 test verbs, `test_d1 n=240` chance `16.7%` Joint, `test_d2 n=120` chance `12.5%`
    Joint) comparing 6 arms including explicit `ctrl_span_deletion_only` (`apply_r_super=False`),
    fair `ctrl_2vec_flat_procrustes`, Wave 14-A `wave14_subspace_factored_npd_mahal` vs
    asymmetric `ctrl_asym_whitened_collapse`, `wave14_subspace_factored_npd_cos`, and `BOW`.
  - Pillar W3-b: Multi-Step Symbolic Depth `L in {1, 2, 4, 6, 8}` (`n = 20` fresh unseen seeds
    `64001..64020`, per-step spherical normalization, ZERO 1-step anchors!) comparing
    subspace-factored block-orthogonal `I_outer (+) Q_in` (`O(16)`) vs single-vector
    contractive (`alpha = 0.75`), unconstrained Ridge (non-orthogonal), and per-step
    normalized commuting Abelian `SO(2)^8`.
  - Pillar W4-a & W4-b: Wave 14 Thm 4 Affine Midpoint-Centered Fiber-Localized Involution
    (`affineReflect m P x = m + (I - 2 P)(x - m)`) vs global origin-anchored Householder `R_not`,
    delete-only `R = I`, and matched-rank random affine reflection on:
      (a) Exact Track B3 strictly disjoint cross-domain split (`cal_60 / val_20 / test_40`),
      (b) 8-domain within-domain held-out unseen-word antonym benchmark (`6 cal / 2 val / 2 test`
          per domain = `48 cal / 16 val / 16 test`, `0` shared words across splits, isolating
          Wave 14 Thm 4's `1/k` multi-domain Bessel ceiling!).
    All W4 CIs and p-values use pair- or frame-clustered bootstrap (`n_boot = 10,000`).
  - Pillar W5: Wave 14 Thm 5 Contrastive Dark-Knowledge Trajectory Separation (`J^+ - alpha J^-`)
    across `n = 20` fresh seeds (`64001..64020`) on real 50K `S^127` high-overlap semantic
    neighborhoods (`c in [0.45, 0.85]`) + exact `S^3 ~= SU(2)` `BridgeLohe` validation of
    Goldilocks window `c^2 < alpha < 1/c^2`, midpoint hallucination (`alpha = -1`), and
    target-bias slope `-alpha c sqrt(1 - c^2)`.

Zero neural networks, zero backpropagation, zero autograd, zero SGD, 0 MPS bytes.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from transformers import AutoTokenizer

# Strictly enforce CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent
_PLATONIC_CANDIDATES = [
    ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds",
    ROOT.parents[3] / "coherence-lattice" / "platonic-manifolds",
]
PLATONIC_ROOT = next(p for p in _PLATONIC_CANDIDATES if (p / "zero_nn").exists())
CACHE_DIR = ROOT / "cache"
PREREG_MD = ROOT / "PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md"
OUT_JSON = ROOT / "results_wave14_w3_w4_w5_symbolic.json"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
GPT2_SNAP = HF_HUB / "models--gpt2" / "snapshots" / "607a30d783dfa663caf39e06633721c8d4cfcd7e"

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
    fit_commuting_signed_orthogonal,
    fit_procrustes_orthogonal,
    fit_ridge_linear_operator,
    fit_symmetric_mahalanobis_whitener,
    fold_sequence_with_r_super,
    holm_adjust,
    householder_origin_reflection,
    max_orthogonality_error,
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


def paired_bootstrap_ci_p(
    diff: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 14099,
) -> Dict[str, Any]:
    """Two-sided paired bootstrap mean, 95% CI, and exact Monte Carlo p-value on cluster diffs."""
    d = np.asarray(diff, dtype=np.float64).ravel()
    n = len(d)
    obs = float(np.mean(d))
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = np.mean(d[idx], axis=1)
    ci_lo, ci_hi = float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
    # Two-sided sign-flip / centered bootstrap p-value
    p_le = float((np.sum(means <= 0.0) + 1) / (n_boot + 1))
    p_ge = float((np.sum(means >= 0.0) + 1) / (n_boot + 1))
    p_2s = float(min(1.0, 2.0 * min(p_le, p_ge)))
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


# =============================================================================
# PILLAR W3-a — REAL 50K ENGLISH NESTED CLAUSES (FAIR PARITY & MAHALANOBIS)
# =============================================================================


def run_pillar_w3a(U64: np.ndarray, W64: np.ndarray, gpt2_tok: Any) -> Dict[str, Any]:
    print("\n=== [Pillar W3-a] Real 50K English Nested Clauses (Subspace-Factored + Fair Parity + Wave 14-A Mahalanobis) ===", flush=True)
    splits = build_b2_intrinsic_role_splits()
    cal_d0 = splits["cal_d0"]
    cal_d1 = splits["cal_d1"]
    test_d1 = splits["test_d1"]
    test_d2 = splits["test_d2"]

    # Map every single-token word in cal/test nouns & verbs cleanly
    all_words = list(CAL_NOUNS_40) + list(TEST_NOUNS_40) + list(CAL_VERBS_16) + list(TEST_VERBS_16)
    word_to_id = {}
    for w in all_words:
        tids = gpt2_tok.encode(" " + w, add_special_tokens=False)
        assert len(tids) == 1, f"Not single token: {w}"
        word_to_id[w] = tids[0]

    noun_to_id = {w: word_to_id[w] for w in list(CAL_NOUNS_40) + list(TEST_NOUNS_40)}
    test_noun_ids = np.array([noun_to_id[w] for w in TEST_NOUNS_40], dtype=np.int64)
    test_noun_idx = {w: i for i, w in enumerate(TEST_NOUNS_40)}
    cal_noun_ids = np.array([noun_to_id[w] for w in CAL_NOUNS_40], dtype=np.int64)

    # Top-12 unsupervised SVD of frozen 50K active U_out -> embedded into D = 64 (4 x 12D slots + 16D sink)
    active = np.linalg.norm(U64, axis=1) > 1e-12
    gram_u = U64[active].T @ U64[active]
    evals, evecs = np.linalg.eigh(0.5 * (gram_u + gram_u.T))
    V12 = evecs[:, np.argsort(evals)[::-1][:12]]
    E_real_50k = row_l2_normalize(U64 @ V12)  # (50257, 12)

    d_e = 12
    D = 64
    rng_p = np.random.default_rng(14031)
    Q_slot, _ = np.linalg.qr(rng_p.standard_normal((D, D)))
    # 4 orthogonal 12D role slots: 0=MatS, 1=MatO (outer 32D subspace), 2=EmbS, 3=EmbO (inner 32D subspace)
    P_slot = [Q_slot[s * d_e : (s + 1) * d_e, :] for s in range(4)]  # each (12, 64)
    # Also define explicit 32D outer/inner basis for subspace-factored block-orthogonal I_outer (+) Q_in!
    Q_out_basis = Q_slot[:32, :]   # (32, 64) contains slots 0, 1 + 8D outer sink
    Q_in_basis = Q_slot[32:, :]    # (32, 64) contains slots 2, 3 + 8D inner sink

    def _z_vec(tid: int) -> np.ndarray:
        return E_real_50k[tid] @ P_slot[0]

    # Unsupervised k = 6 spherical Lloyd clustering on calibration words (exact distinct labels, fixing P2-5!)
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

    def _run_seq(tks: List[int], ops: List[int], R_ops: np.ndarray) -> np.ndarray:
        h = np.zeros(D, dtype=np.float64)
        for tid, op in zip(tks, ops):
            h = (h + _z_vec(tid)) @ R_ops[op]
        return h

    def _fit_gs(dataset: List[Tuple[List[int], List[int], np.ndarray]], n_sweeps: int = 28, seed_gs: int = 14032) -> np.ndarray:
        rng = np.random.default_rng(seed_gs)
        R_ops = np.array([np.eye(D, dtype=np.float64) for _ in range(n_ops)])
        for k in range(n_ops):
            R_ops[k] = fit_procrustes_orthogonal(np.eye(D) + 0.05 * rng.standard_normal((D, D)))

        def _obj(Ro: np.ndarray) -> float:
            tot = 0.0
            for tks, ops, y in dataset:
                h = _run_seq(tks, ops, Ro)
                tot += float(np.dot(h, y))
            return tot

        cur_o = _obj(R_ops)
        nf = float(max(len(dataset), 1))
        for _ in range(n_sweeps):
            for k in range(n_ops):
                M_k = np.zeros((D, D), dtype=np.float64)
                hit = False
                for tks, ops, y in dataset:
                    L = len(tks)
                    ub = np.zeros((L, D), dtype=np.float64)
                    h = np.zeros(D, dtype=np.float64)
                    for t in range(L):
                        ub[t] = h + _z_vec(tks[t])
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
    d0_data, inner_data, d1_out_flat, d1_in_flat = [], [], [], []
    for ex in cal_d0:
        tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
        ops = [_tok_cluster(t) for t in tks]
        y_out = (E_real_50k[noun_to_id[ex["matrix_subj"]]] @ P_slot[0] + E_real_50k[noun_to_id[ex["matrix_obj"]]] @ P_slot[1]) / math.sqrt(2.0)
        d0_data.append((tks, ops, y_out))

    for ex in cal_d1:
        tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
        ops = [_tok_cluster(t) for t in tks]
        y_out = (E_real_50k[noun_to_id[ex["matrix_subj"]]] @ P_slot[0] + E_real_50k[noun_to_id[ex["matrix_obj"]]] @ P_slot[1]) / math.sqrt(2.0)
        y_in = (E_real_50k[noun_to_id[ex["emb_subj"]]] @ P_slot[2] + E_real_50k[noun_to_id[ex["emb_obj"]]] @ P_slot[3]) / math.sqrt(2.0)
        d1_out_flat.append((tks, ops, y_out))
        d1_in_flat.append((tks, ops, y_in))
        peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rel_tok_ids, tau_gain=-0.10)
        if peel["depth"] == 1:
            cl = peel["clauses"][0]
            in_tks = [cl["head_tok"]] + cl["span_toks"]
            inner_data.append((in_tks, [_tok_cluster(t) for t in in_tks], y_in))

    # 1. Fit NPD banks (R_out on cal_d0, R_in on peeled inner clauses, R_locked on peeled cal_d1)
    R_out = _fit_gs(d0_data, n_sweeps=28, seed_gs=14032)
    R_in = _fit_gs(inner_data, n_sweeps=28, seed_gs=14033)
    Hb_l, Hn_l = [], []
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
        h_b = _run_seq(skel[: site + 1], sk_ops[: site + 1], R_out)
        R_tail = np.eye(D, dtype=np.float64)
        z_tail = np.zeros(D, dtype=np.float64)
        for t in range(site + 1, len(skel)):
            Rt = R_out[sk_ops[t]]
            R_tail = R_tail @ Rt
            z_tail = (z_tail + _z_vec(skel[t])) @ Rt
        y_out = (E_real_50k[noun_to_id[ex["matrix_subj"]]] @ P_slot[0] + E_real_50k[noun_to_id[ex["matrix_obj"]]] @ P_slot[1]) / math.sqrt(2.0)
        Hb_l.append(h_b)
        Hn_l.append((y_out - z_tail) @ R_tail.T)
    R_locked = fit_procrustes_orthogonal(np.asarray(Hb_l).T @ np.asarray(Hn_l) + 10.0 * np.eye(D))

    # 2. Fair 2-vector flat comparator (2 separate banks `R_flat_out`, `R_flat_in` & 2 state vectors, ZERO clause folding!)
    R_flat_out = _fit_gs(d0_data + d1_out_flat, n_sweeps=28, seed_gs=14034)
    R_flat_in = _fit_gs(d1_in_flat, n_sweeps=28, seed_gs=14035)

    # 3. BOW readout fitted strictly on cal_d1
    X_bow_cal = np.vstack([np.mean(np.vstack([_z_vec(tid) for tid in tks]), axis=0) for tks, _, _ in d1_out_flat])
    Y_bow_cal = np.vstack([(y1 + y2) / math.sqrt(2.0) for (_, _, y1), (_, _, y2) in zip(d1_out_flat, d1_in_flat)])
    W_bow = fit_procrustes_orthogonal(X_bow_cal.T @ Y_bow_cal + 1e-4 * np.eye(D))

    # 4. Wave 14-A Symmetric Mahalanobis whitener (eps tuned via 5-fold CV strictly on cal nouns/sentences!)
    # Fit bath covariance strictly on active 50K U_out projected to d_e=12 (zero test nouns peeking!)
    E_cal_nouns = E_real_50k[cal_noun_ids]
    # Add realistic hub skew from 50K active vocabulary (all active non-test rows!)
    non_test_mask = active.copy()
    non_test_mask[test_noun_ids] = False
    E_bath_train = E_real_50k[non_test_mask]

    # Select eps_mahal strictly on cal_d1 40-cal-noun Top-1 (zero test peeking!)
    eps_grid = [0.005, 0.02, 0.1, 0.5, 2.0]
    best_eps_m, best_cal_t1 = 0.1, -1.0
    for eps_m in eps_grid:
        wh_try = fit_symmetric_mahalanobis_whitener(E_bath_train, eps=eps_m)
        hits = []
        for ex in cal_d1[:80]:
            tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
            peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rel_tok_ids, tau_gain=-0.10, max_depth=2)
            skel = peel["skeleton"]
            sk_ops = [_tok_cluster(t) for t in skel]
            h_o = _run_seq(skel, sk_ops, R_out)
            proj = (h_o @ P_slot[0].T)[None, :]
            sc = symmetric_mahalanobis_cosine(proj, E_cal_nouns, wh_try["W_inv_sqrt"])[0]
            hits.append(1.0 if CAL_NOUNS_40[int(np.argmax(sc))] == ex["matrix_subj"] else 0.0)
        acc_c = float(np.mean(hits))
        if acc_c > best_cal_t1:
            best_cal_t1 = acc_c
            best_eps_m = eps_m
    wh_best = fit_symmetric_mahalanobis_whitener(E_bath_train, eps=best_eps_m)
    print(f"  [W3-a cal] Selected symmetric Mahalanobis eps={best_eps_m} (cond={wh_best['cond_number']:.2f}, cal_t1={best_cal_t1*100:.1f}%)", flush=True)

    E_test_de = E_real_50k[test_noun_ids]  # (40, 12)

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
        "wave14_subspace_factored_npd_mahal",
        "wave14_subspace_factored_npd_cos",
        "ctrl_span_deletion_only",
        "ctrl_2vec_flat_procrustes",
        "ctrl_asym_whitened_collapse",
        "real_en_bow_mean",
    ]

    out_splits: Dict[str, Any] = {}
    vec_store: Dict[str, Dict[str, np.ndarray]] = {}

    for depth_tag, split_exs in [("test_d1", test_d1), ("test_d2", test_d2)]:
        res_s: Dict[str, Any] = {}
        vecs_s: Dict[str, Dict[str, np.ndarray]] = {}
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

                if arm in ("wave14_subspace_factored_npd_mahal", "wave14_subspace_factored_npd_cos", "ctrl_span_deletion_only", "ctrl_asym_whitened_collapse"):
                    apply_rs = arm != "ctrl_span_deletion_only"
                    peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rel_tok_ids, tau_gain=-0.10, max_depth=2)
                    skel = peel["skeleton"]
                    sk_ops = [_tok_cluster(t) for t in skel]
                    X_v, R_v, spans_v, lock_v = [], [], [], []
                    for pos_i, tid in enumerate(skel):
                        X_v.append(_z_vec(tid))
                        R_v.append(R_out[sk_ops[pos_i]])
                        if peel["attached_spans"][pos_i]:
                            sp_idx = len(X_v)
                            X_v.append(np.zeros(D, dtype=np.float64))
                            R_comp = np.eye(D, dtype=np.float64)
                            for _ in peel["attached_spans"][pos_i]:
                                R_comp = R_comp @ R_locked
                            R_v.append(R_comp)
                            spans_v.append((sp_idx, sp_idx))
                            lock_v.append(R_comp)
                    fres = fold_sequence_with_r_super(
                        np.asarray(X_v), np.asarray(R_v), spans=spans_v,
                        r_locked_override=lock_v, apply_r_super=apply_rs, inject_super_state=False,
                    )
                    h_out = fres.outer_state
                    if peel["clauses"]:
                        cl_in = peel["clauses"][0]
                        in_tks = [cl_in["head_tok"]] + cl_in["span_toks"]
                        h_in = _run_seq(in_tks, [_tok_cluster(t) for t in in_tks], R_in)
                    else:
                        h_in = _run_seq(tks, ops, R_in)
                    dmode = "mahal" if arm == "wave14_subspace_factored_npd_mahal" else ("asym" if arm == "ctrl_asym_whitened_collapse" else "cos")
                elif arm == "ctrl_2vec_flat_procrustes":
                    # Fair 2-vector flat comparator (2 banks & 2 state vectors, zero folding!)
                    h_out = _run_seq(tks, ops, R_flat_out)
                    h_in = _run_seq(tks, ops, R_flat_in)
                    dmode = "cos"
                else:
                    hb = np.mean(np.vstack([_z_vec(tid) for tid in tks]), axis=0) @ W_bow
                    h_out, h_in = hb, hb
                    dmode = "cos"

                a_ms, t_ms = _decode(h_out @ P_slot[0].T, ex["matrix_subj"], mat_cands, dmode)
                a_mo, _ = _decode(h_out @ P_slot[1].T, ex["matrix_obj"], mat_cands, dmode)
                a_es, t_es = _decode(h_in @ P_slot[2].T, true_es, emb_cands, dmode)
                a_eo, _ = _decode(h_in @ P_slot[3].T, true_eo, emb_cands, dmode)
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
                f"  [W3-a {depth_tag} {arm:34s}] MatS={100*res_s[arm]['mat_subj_in']:5.1f}% EmbS={100*res_s[arm]['emb_subj_in']:5.1f}% "
                f"Joint={100*res_s[arm]['joint_in']:5.1f}% | 40w(MS/ES/Avg)={100*res_s[arm]['mat_subj_40way']:4.1f}/{100*res_s[arm]['emb_subj_40way']:4.1f}/{100*res_s[arm]['mean_40way_top1']:4.1f}%",
                flush=True,
            )
        out_splits[depth_tag] = res_s
        vec_store[depth_tag] = vecs_s

    return {
        "chance_baselines": {"test_d1_joint": 1.0 / 6.0, "test_d2_joint": 1.0 / 8.0, "40way": 1.0 / 40.0},
        "mahalanobis_eps_cal": best_eps_m,
        "mahalanobis_cond_number": wh_best["cond_number"],
        "splits": out_splits,
        "_vecs": vec_store,
    }


# =============================================================================
# PILLAR W3-b — MULTI-STEP SYMBOLIC DEPTH L=1..8 (NORMALIZED, NO 1-STEP ANCHORS)
# =============================================================================


def run_pillar_w3b() -> Dict[str, Any]:
    print("\n=== [Pillar W3-b] Multi-Step Symbolic Depth L=1..8 (Per-Step Norm, ZERO 1-Step Anchors, 20 Seeds) ===", flush=True)
    D_out, D_in = 8, 8
    D = D_out + D_in
    n_ops = 4
    depths = [1, 2, 4, 6, 8]
    seeds = list(range(64001, 64021))
    arms = ["subspace_factored_orth_O16", "single_vec_contractive", "unconstrained_ridge", "commuting_abelian_norm"]

    acc_by_depth: Dict[str, Dict[int, List[float]]] = {a: {L: [] for L in depths} for a in arms}
    err_by_depth: Dict[str, Dict[int, List[float]]] = {a: {L: [] for L in depths} for a in arms}

    for sd in seeds:
        rng = np.random.default_rng(sd)
        # Ground-truth outer entities (16 cal + 16 unseen test) in R^8, inner entities (16 cal + 16 unseen test) in R^8
        E_out_all = row_l2_normalize(rng.standard_normal((32, D_out)))
        E_in_all = row_l2_normalize(rng.standard_normal((32, D_in)))
        # Ground-truth non-abelian inner operators Q_in^* in O(8), lifted as I_8 (+) Q_in^*
        Q_in_true = []
        for _ in range(n_ops):
            M = rng.standard_normal((D_in, D_in))
            Q, _ = np.linalg.qr(M)
            Q_in_true.append(Q)
        Q_in_true = np.asarray(Q_in_true)  # (4, 8, 8)
        M_true = np.array([block_diag_orthogonal(np.eye(D_out), Q_in_true[k]) for k in range(n_ops)])

        # Multi-step ONLY training data (L=2 & L=3 chains, ZERO 1-step anchors!, sigma=0.05 noise)
        # Strictly on cal entities 0..15!
        cal_seqs = []
        for _ in range(240):
            eo = int(rng.integers(0, 16))
            ei = int(rng.integers(0, 16))
            L_tr = int(rng.choice([2, 3]))
            seq_ops = [int(rng.integers(0, n_ops)) for _ in range(L_tr)]
            h0 = np.concatenate([E_out_all[eo], E_in_all[ei]]) / math.sqrt(2.0)
            h_gt = h0.copy()
            for op in seq_ops:
                h_gt = h_gt @ M_true[op]
            y_noisy = h_gt + 0.05 * rng.standard_normal(D)
            y_noisy = y_noisy / np.linalg.norm(y_noisy)
            cal_seqs.append((h0, seq_ops, y_noisy))

        # Fit operators strictly from multi-step L=2,3 trajectories (zero 1-step anchors!) via Gauss-Seidel sweeps
        def _fit_multistep(mode: str) -> Tuple[np.ndarray, Any]:
            if mode == "subspace_factored_orth_O16":
                # Fit Q_in in O(8) directly on inner slice while structurally locking I_outer!
                Q_est = np.array([fit_procrustes_orthogonal(np.eye(D_in) + 0.1 * rng.standard_normal((D_in, D_in))) for _ in range(n_ops)])
                for _ in range(25):
                    for k in range(n_ops):
                        Mk = np.zeros((D_in, D_in))
                        for h0, sops, yn in cal_seqs:
                            L_s = len(sops)
                            # Forward inner states
                            st = [h0[D_out:].copy()]
                            for op in sops:
                                st.append(st[-1] @ Q_est[op])
                            bv = yn[D_out:].copy()
                            for t in range(L_s - 1, -1, -1):
                                if sops[t] == k:
                                    Mk += np.outer(st[t], bv)
                                bv = bv @ Q_est[sops[t]].T
                        if np.linalg.norm(Mk) > 1e-12:
                            Q_est[k] = fit_procrustes_orthogonal(Mk + 0.5 * Q_est[k])
                return np.array([block_diag_orthogonal(np.eye(D_out), Q_est[k]) for k in range(n_ops)]), None

            elif mode == "unconstrained_ridge":
                # Unconstrained linear Ridge operators in R^{16x16} (non-orthogonal: can blow up or decay!)
                A_est = np.array([np.eye(D) + 0.05 * rng.standard_normal((D, D)) for _ in range(n_ops)])
                for _ in range(20):
                    for k in range(n_ops):
                        Gk = np.zeros((D, D))
                        Mk = np.zeros((D, D))
                        for h0, sops, yn in cal_seqs:
                            L_s = len(sops)
                            st = [h0.copy()]
                            for op in sops:
                                st.append(st[-1] @ A_est[op])
                            # Propagate residual back linearly for slot k
                            R_after = np.eye(D)
                            for t in range(L_s - 1, -1, -1):
                                if sops[t] == k:
                                    # Target at step t: yn ~ st[t] @ A_k @ R_after
                                    # Accumulate normal eq in R_after=I approximation via right-inverse/transpose
                                    Gk += np.outer(st[t], st[t])
                                    Mk += np.outer(st[t], yn @ R_after.T)
                                R_after = A_est[sops[t]] @ R_after
                        if np.linalg.norm(Mk) > 1e-12:
                            A_est[k] = fit_ridge_linear_operator(Gk, Mk, reg_lam=0.5, shrink_to_identity=True)
                return A_est, None

            elif mode == "commuting_abelian_norm":
                # Shared-basis commuting SO(2)^8 operators in O(16) fitted from multi-step trajectories
                # First fit one Procrustes generator for Q_ab basis
                R_init = np.array([fit_procrustes_orthogonal(np.eye(D) + 0.1 * rng.standard_normal((D, D))) for _ in range(n_ops)])
                Q_ab = real_schur_torus_basis(R_init[0])
                R_est = np.array([fit_abelian_torus_u1(R_init[k], Q_basis=Q_ab) for k in range(n_ops)])
                for _ in range(25):
                    for k in range(n_ops):
                        Mk = np.zeros((D, D))
                        for h0, sops, yn in cal_seqs:
                            L_s = len(sops)
                            st = [h0.copy()]
                            for op in sops:
                                nxt = st[-1] @ R_est[op]
                                st.append(nxt / max(np.linalg.norm(nxt), 1e-12))
                            bv = yn.copy()
                            for t in range(L_s - 1, -1, -1):
                                if sops[t] == k:
                                    Mk += np.outer(st[t], bv)
                                bv = bv @ R_est[sops[t]].T
                        if np.linalg.norm(Mk) > 1e-12:
                            R_est[k] = fit_abelian_torus_u1(Mk + 0.5 * R_est[k], Q_basis=Q_ab)
                return R_est, Q_ab

            else:  # single_vec_contractive (alpha=0.75 single-vector recurrence with inner interference)
                # Fit shared O(16) operators on cal_seqs
                R_est = np.array([fit_procrustes_orthogonal(np.eye(D) + 0.1 * rng.standard_normal((D, D))) for _ in range(n_ops)])
                for _ in range(20):
                    for k in range(n_ops):
                        Mk = np.zeros((D, D))
                        for h0, sops, yn in cal_seqs:
                            L_s = len(sops)
                            st = [h0.copy()]
                            for op in sops:
                                st.append(st[-1] @ R_est[op])
                            bv = yn.copy()
                            for t in range(L_s - 1, -1, -1):
                                if sops[t] == k:
                                    Mk += np.outer(st[t], bv)
                                bv = bv @ R_est[sops[t]].T
                        if np.linalg.norm(Mk) > 1e-12:
                            R_est[k] = fit_procrustes_orthogonal(Mk + 0.5 * R_est[k])
                return R_est, None

        fitted_ops = {a: _fit_multistep(a)[0] for a in arms}
        E_out_test = E_out_all[16:]  # 16 strictly unseen outer entities
        E_in_test = E_in_all[16:]    # 16 strictly unseen inner entities

        # Evaluate across unseen depths L in {1, 2, 4, 6, 8} on 80 unseen entity-pair trajectories per depth
        for L in depths:
            n_eval = 80
            # Sample fixed unseen trajectories per seed/depth
            eval_cases = []
            for _ in range(n_eval):
                eo = int(rng.integers(0, 16))
                ei = int(rng.integers(0, 16))
                sops = [int(rng.integers(0, n_ops)) for _ in range(L)]
                # Per-step bounded inner-clause interference (zero on outer subspace for factored; ambient for contractive!)
                u_noise = [0.20 * row_l2_normalize(rng.standard_normal((1, D)))[0] for _ in range(L)]
                h0 = np.concatenate([E_out_test[eo], E_in_test[ei]]) / math.sqrt(2.0)
                h_gt = h0.copy()
                for op in sops:
                    h_gt = h_gt @ M_true[op]
                # Ground-truth transformed inner entity (for 16-way inner readout)
                R_gt_in = np.eye(D_in)
                for op in sops:
                    R_gt_in = R_gt_in @ Q_in_true[op]
                eval_cases.append((eo, ei, sops, u_noise, h0, h_gt, R_gt_in))

            for arm in arms:
                ops_m = fitted_ops[arm]
                hits_j, errs_l2 = [], []
                for eo, ei, sops, u_noise, h0, h_gt, R_gt_in in eval_cases:
                    h = h0.copy()
                    for step_i, op in enumerate(sops):
                        if arm == "single_vec_contractive":
                            # Single-vector contractive recurrence h_{t+1} = alpha * (h_t @ R) + u_t, per-step normalized
                            h = 0.75 * (h @ ops_m[op]) + u_noise[step_i]
                            h = h / max(np.linalg.norm(h), 1e-12)
                        elif arm == "unconstrained_ridge":
                            # Unconstrained non-orthogonal linear transport (no forced O(D) constraint!)
                            h = h @ ops_m[op]
                        else:
                            # Per-step spherical normalization on both subspace_factored_orth_O16 and commuting_abelian_norm!
                            h = h @ ops_m[op]
                            h = h / max(np.linalg.norm(h), 1e-12)
                    errs_l2.append(float(np.linalg.norm(h - h_gt)))
                    # Outer 16-way retrieval + Inner 16-way retrieval (using true composed target basis E_in_test @ R_gt_in)
                    pred_out = int(np.argmax(E_out_test @ h[:D_out]))
                    pred_in = int(np.argmax((E_in_test @ R_gt_in) @ h[D_out:]))
                    hits_j.append(1.0 if (pred_out == eo and pred_in == ei) else 0.0)
                acc_by_depth[arm][L].append(float(np.mean(hits_j)))
                err_by_depth[arm][L].append(float(np.mean(errs_l2)))

    summary = {}
    for arm in arms:
        summary[arm] = {
            f"L{L}": {
                "joint_acc_mean": float(np.mean(acc_by_depth[arm][L])),
                "joint_acc_std": float(np.std(acc_by_depth[arm][L], ddof=1)),
                "l2_err_mean": float(np.mean(err_by_depth[arm][L])),
                "per_seed_acc": acc_by_depth[arm][L],
                "per_seed_err": err_by_depth[arm][L],
            }
            for L in depths
        }
        line = " | ".join(f"L={L}: {100*summary[arm][f'L{L}']['joint_acc_mean']:5.1f}% (err={summary[arm][f'L{L}']['l2_err_mean']:.3f})" for L in depths)
        print(f"  [W3-b {arm:28s}] {line}", flush=True)

    return {
        "n_seeds": len(seeds),
        "depths": depths,
        "arms": summary,
        "_acc_L8": {a: np.array(acc_by_depth[a][8]) for a in arms},
        "_err_L8": {a: np.array(err_by_depth[a][8]) for a in arms},
    }


# =============================================================================
# PILLAR W4 — AFFINE MIDPOINT-CENTERED FIBER INVOLUTION (W4-a & W4-b)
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


def run_pillar_w4(U64: np.ndarray, W64: np.ndarray, gpt2_tok: Any) -> Dict[str, Any]:
    print("\n=== [Pillar W4] Wave 14 Thm 4 Affine Midpoint-Centered Fiber Involution (W4-a Cross-Domain + W4-b Within-Domain) ===", flush=True)
    inv_s2 = 1.0 / math.sqrt(2.0)
    Z64 = np.hstack([U64 * inv_s2, W64 * inv_s2])  # exact float64 unit-norm 256D!

    def _enc(w: str) -> int:
        tids = gpt2_tok.encode(" " + w, add_special_tokens=False)
        assert len(tids) == 1, f"Not single token: {w}"
        return tids[0]

    def _fit_origin_global(cal_p: np.ndarray, cal_n: np.ndarray, val_p: np.ndarray, val_n: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
        """Track B3 global origin-anchored involutory Procrustes reflection (det = -1) locked on val."""
        D_u = U64[cal_p] - U64[cal_n]
        D_w = W64[cal_p] - W64[cal_n]
        _, _, Vt_u = np.linalg.svd(D_u, full_matrices=False)
        _, _, Vt_w = np.linalg.svd(D_w, full_matrices=False)
        # Also test exact involutory Procrustes: top odd-k eigenvectors of -(A^T B + B^T A)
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
        cal_doms: np.ndarray | None = None,
        val_doms: np.ndarray | None = None,
        test_doms: np.ndarray | None = None,
        k_grid: List[int] = [1, 2, 4, 6, 8],
        r_grid: List[int] = [1, 2, 4, 8],
    ) -> Dict[str, Any]:
        # Verify strict 0-overlap across cal / val / test!
        cal_w = {w for p in cal_pairs for w in p}
        val_w = {w for p in val_pairs for w in p}
        te_w = {w for p in test_pairs for w in p}
        assert cal_w.isdisjoint(val_w) and cal_w.isdisjoint(te_w) and val_w.isdisjoint(te_w), f"Word leak in {label}!"

        cal_p = np.array([_enc(a) for a, _ in cal_pairs], dtype=np.int64)
        cal_n = np.array([_enc(b) for _, b in cal_pairs], dtype=np.int64)
        val_p = np.array([_enc(a) for a, _ in val_pairs], dtype=np.int64)
        val_n = np.array([_enc(b) for _, b in val_pairs], dtype=np.int64)
        te_p = np.array([_enc(a) for a, _ in test_pairs], dtype=np.int64)
        te_n = np.array([_enc(b) for _, b in test_pairs], dtype=np.int64)
        nt_ids = np.array([_enc(w) for w in neut_words], dtype=np.int64)

        # 1. Fit global origin-anchored reflection on cal -> val
        Ru_orig, Rw_orig, k_orig = _fit_origin_global(cal_p, cal_n, val_p, val_n)

        # 2. Fit Wave 14 Thm 4 affine midpoint-centered fiber reflection strictly on cal -> val (unsupervised routing!)
        best_aff_cfg = {"K": 1, "r": 1, "val_bidir": -1e9}
        best_mdl_u = None
        best_mdl_w = None
        for K in k_grid:
            if K > len(cal_p):
                continue
            for r in r_grid:
                mu = fit_affine_domain_reflections(U64[cal_p], U64[cal_n], n_domains=K, rank=r, seed=14041)
                mw = fit_affine_domain_reflections(W64[cal_p], W64[cal_n], n_domains=K, rank=r, seed=14041)
                # Note: route via unified Z midpoint or U midpoint — let's route consistently on U64 for both U and W!
                Up_v, d_vp = route_and_apply_affine_reflection(U64[val_p], mu, renormalize_sphere=True)
                Wp_v, _ = route_and_apply_affine_reflection(W64[val_p], mw, domain_override=d_vp, renormalize_sphere=True)
                Un_v, d_vn = route_and_apply_affine_reflection(U64[val_n], mu, renormalize_sphere=True)
                Wn_v, _ = route_and_apply_affine_reflection(W64[val_n], mw, domain_override=d_vn, renormalize_sphere=True)
                Zp = Z64[val_p]; Zn = Z64[val_n]
                Zp_t = np.hstack([Up_v * inv_s2, Wp_v * inv_s2])
                Zn_t = np.hstack([Un_v * inv_s2, Wn_v * inv_s2])
                sc = 0.5 * float(np.mean(np.sum(Zp_t * Zn, axis=1) - np.sum(Zp * Zn, axis=1)) + np.mean(np.sum(Zn_t * Zp, axis=1) - np.sum(Zn * Zp, axis=1)))
                if sc > best_aff_cfg["val_bidir"]:
                    best_aff_cfg = {"K": K, "r": r, "val_bidir": sc}
                    best_mdl_u, best_mdl_w = mu, mw

        # Also fit domain-labeled affine model if domain labels exist (W4-b: train-only domain labels, test routed UNSUPERVISED!)
        dom_mdl_u = dom_mdl_w = None
        best_dom_r = 1
        if cal_doms is not None:
            best_dv = -1e9
            for r in r_grid:
                mu = fit_affine_domain_reflections(U64[cal_p], U64[cal_n], n_domains=int(np.max(cal_doms) + 1), rank=r, domain_labels=cal_doms)
                mw = fit_affine_domain_reflections(W64[cal_p], W64[cal_n], n_domains=int(np.max(cal_doms) + 1), rank=r, domain_labels=cal_doms)
                # Route val purely unsupervised via nearest midpoint centroid!
                Up_v, d_vp = route_and_apply_affine_reflection(U64[val_p], mu, renormalize_sphere=True)
                Wp_v, _ = route_and_apply_affine_reflection(W64[val_p], mw, domain_override=d_vp, renormalize_sphere=True)
                Un_v, d_vn = route_and_apply_affine_reflection(U64[val_n], mu, renormalize_sphere=True)
                Wn_v, _ = route_and_apply_affine_reflection(W64[val_n], mw, domain_override=d_vn, renormalize_sphere=True)
                Zp = Z64[val_p]; Zn = Z64[val_n]
                Zp_t = np.hstack([Up_v * inv_s2, Wp_v * inv_s2])
                Zn_t = np.hstack([Un_v * inv_s2, Wn_v * inv_s2])
                sc = 0.5 * float(np.mean(np.sum(Zp_t * Zn, axis=1) - np.sum(Zp * Zn, axis=1)) + np.mean(np.sum(Zn_t * Zp, axis=1) - np.sum(Zn * Zp, axis=1)))
                if sc > best_dv:
                    best_dv, best_dom_r, dom_mdl_u, dom_mdl_w = sc, r, mu, mw

        # Choose primary affine hero: domain-calibrated (unsupervised test routing) for W4-b, unsupervised K for W4-a
        hero_mu = dom_mdl_u if dom_mdl_u is not None else best_mdl_u
        hero_mw = dom_mdl_w if dom_mdl_w is not None else best_mdl_w

        # Helper to evaluate any word transform on pair-clustered word & sentence metrics
        def _eval_arm(transform_u_w_fn, name_a: str) -> Dict[str, Any]:
            Up_1, Wp_1 = transform_u_w_fn(te_p, False, 1)
            Un_1, Wn_1 = transform_u_w_fn(te_n, True, 1)
            Up_2, Wp_2 = transform_u_w_fn(te_p, False, 2)  # exact unrenormalized double-negation check inside fn!
            Unt_1, Wnt_1 = transform_u_w_fn(nt_ids, False, 1)

            Zp = Z64[te_p]; Zn = Z64[te_n]; Znt = Z64[nt_ids]
            Zp_1 = np.hstack([row_l2_normalize(Up_1) * inv_s2, row_l2_normalize(Wp_1) * inv_s2])
            Zn_1 = np.hstack([row_l2_normalize(Un_1) * inv_s2, row_l2_normalize(Wn_1) * inv_s2])
            Znt_1 = np.hstack([row_l2_normalize(Unt_1) * inv_s2, row_l2_normalize(Wnt_1) * inv_s2])

            # Pair-clustered word bidir delta (average of fwd & rev per pair -> exact independent pair clusters!)
            d_fwd = np.sum(Zp_1 * Zn, axis=1) - np.sum(Zp * Zn, axis=1)
            d_rev = np.sum(Zn_1 * Zp, axis=1) - np.sum(Zn * Zp, axis=1)
            pair_word_bidir = 0.5 * (d_fwd + d_rev)

            # Exact involution error (unrenormalized T(T(x)) - x in float64!)
            inv_err_u = float(np.max(np.linalg.norm(Up_2 - U64[te_p], axis=1)))
            inv_err_w = float(np.max(np.linalg.norm(Wp_2 - W64[te_p], axis=1)))

            # Sentence-level evaluation: frame + target adjective vs frame + "not" + source adjective
            # Under delete-only scope (removing "not" token and applying operator to target adj),
            # sentence embedding = mean of frame token Z's + operator(adj) Z!
            sent_pair_bidir = []
            for pi in range(len(te_p)):
                ftoks = gpt2_tok.encode(frames[pi % len(frames)], add_special_tokens=False)
                f_sum = np.sum(Z64[ftoks], axis=0)
                s_pos = row_l2_normalize((f_sum + Zp[pi])[None, :])[0]
                s_neg = row_l2_normalize((f_sum + Zn[pi])[None, :])[0]
                s_not_pos = row_l2_normalize((f_sum + Zp_1[pi])[None, :])[0]
                s_not_neg = row_l2_normalize((f_sum + Zn_1[pi])[None, :])[0]
                df_s = float(np.dot(s_not_pos, s_neg) - np.dot(s_pos, s_neg))
                dr_s = float(np.dot(s_not_neg, s_pos) - np.dot(s_neg, s_pos))
                sent_pair_bidir.append(0.5 * (df_s + dr_s))
            sent_pair_bidir = np.array(sent_pair_bidir, dtype=np.float64)

            # Pool retrieval (2*N_test - 1 candidates, excluding self)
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

            rec = {
                "word_bidir_dcos": float(np.mean(pair_word_bidir)),
                "word_frac_pos": float(np.mean(pair_word_bidir > 0.0)),
                "sent_bidir_dcos": float(np.mean(sent_pair_bidir)),
                "sent_frac_pos": float(np.mean(sent_pair_bidir > 0.0)),
                "pool_top1": float(np.mean(t1_p)),
                "pool_mrr": float(np.mean(mrr_p)),
                "neutral_self_ret": neut_ret,
                "polar_self_ret": pol_ret,
                "neutral_minus_polar": float(neut_ret - pol_ret),
                "involution_max_err": float(max(inv_err_u, inv_err_w)),
            }
            print(
                f"  [{label} {name_a:24s}] word_dcos={rec['word_bidir_dcos']:+.5f} (+%={100*rec['word_frac_pos']:4.1f}%) | "
                f"sent_dcos={rec['sent_bidir_dcos']:+.5f} | Top1={100*rec['pool_top1']:4.1f}% MRR={rec['pool_mrr']:.4f} | "
                f"neut-pol={rec['neutral_minus_polar']:+.4f} | inv_err={rec['involution_max_err']:.1e}",
                flush=True,
            )
            return {"summary": rec, "_word_pair": pair_word_bidir, "_sent_pair": sent_pair_bidir}

        def _aff_fn(mu, mw, use_oracle_dom=False):
            def _f(ids: np.ndarray, is_neg: bool, power: int):
                U_x, W_x = U64[ids].copy(), W64[ids].copy()
                if use_oracle_dom and test_doms is not None and len(ids) == len(test_doms):
                    dom_i = test_doms
                else:
                    # Route ONCE by initial word's nearest midpoint centroid so T(T(x)) = x is exact on the same fiber!
                    dom_i = np.argmax(row_l2_normalize(U_x) @ mu["routing_centroids"].T, axis=1).astype(np.int32)
                for _ in range(power):
                    U_x, _ = route_and_apply_affine_reflection(U_x, mu, domain_override=dom_i, renormalize_sphere=False)
                    W_x, _ = route_and_apply_affine_reflection(W_x, mw, domain_override=dom_i, renormalize_sphere=False)
                return U_x, W_x
            return _f

        def _orig_fn(ids: np.ndarray, is_neg: bool, power: int):
            U_x, W_x = U64[ids].copy(), W64[ids].copy()
            for _ in range(power):
                U_x = U_x @ Ru_orig
                W_x = W_x @ Rw_orig
            return U_x, W_x

        def _id_fn(ids: np.ndarray, is_neg: bool, power: int):
            return U64[ids].copy(), W64[ids].copy()

        # Matched-rank 20-draw random affine reflection (same midpoints as hero, random rank-r projectors!)
        rng_r = np.random.default_rng(14045)
        rand_word_acc = np.zeros(len(te_p), dtype=np.float64)
        rand_sent_acc = np.zeros(len(te_p), dtype=np.float64)
        n_draws = 20
        for dr in range(n_draws):
            rmu = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in hero_mu.items()}
            rmw = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in hero_mw.items()}
            for ci_d in range(rmu["n_domains"]):
                rk_d = int(rmu["effective_ranks"][ci_d])
                Qu, _ = np.linalg.qr(rng_r.standard_normal((128, rk_d)))
                Qw, _ = np.linalg.qr(rng_r.standard_normal((128, rk_d)))
                rmu["projectors"][ci_d] = Qu @ Qu.T
                rmw["projectors"][ci_d] = Qw @ Qw.T
            r_tmp = _eval_arm(_aff_fn(rmu, rmw), f"_rand_{dr}") if dr == -1 else None
            # Quiet eval for 20 draws
            Up_1, Wp_1 = _aff_fn(rmu, rmw)(te_p, False, 1)
            Un_1, Wn_1 = _aff_fn(rmu, rmw)(te_n, True, 1)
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
                rand_sent_acc[pi] += 0.5 * ((float(np.dot(s_np, s_neg) - np.dot(s_pos, s_neg))) + (float(np.dot(s_nn, s_pos) - np.dot(s_neg, s_pos)))) / n_draws

        arms_out = {
            "affine_domain_fiber": _eval_arm(_aff_fn(hero_mu, hero_mw, use_oracle_dom=False), "affine_domain_fiber"),
            "origin_R_not_global": _eval_arm(_orig_fn, "origin_R_not_global"),
            "delete_only_R_eq_I": _eval_arm(_id_fn, "delete_only_R_eq_I"),
            "random_affine_matched": {
                "summary": {"word_bidir_dcos": float(np.mean(rand_word_acc)), "sent_bidir_dcos": float(np.mean(rand_sent_acc))},
                "_word_pair": rand_word_acc,
                "_sent_pair": rand_sent_acc,
            },
        }
        if test_doms is not None:
            arms_out["affine_domain_oracle_diag"] = _eval_arm(_aff_fn(hero_mu, hero_mw, use_oracle_dom=True), "affine_oracle_diag")
            # Report unsupervised test routing accuracy against true domain IDs!
            dom_pred_p = np.argmax(row_l2_normalize(U64[te_p]) @ hero_mu["routing_centroids"].T, axis=1)
            dom_pred_n = np.argmax(row_l2_normalize(U64[te_n]) @ hero_mu["routing_centroids"].T, axis=1)
            routing_acc = float(0.5 * (np.mean(dom_pred_p == test_doms) + np.mean(dom_pred_n == test_doms)))
        else:
            routing_acc = None

        print(f"  [{label} random_affine_20draw   ] word_dcos={float(np.mean(rand_word_acc)):+.5f} | sent_dcos={float(np.mean(rand_sent_acc)):+.5f}", flush=True)
        return {
            "val_selected_unsup_cfg": best_aff_cfg,
            "val_selected_dom_rank": best_dom_r if dom_mdl_u is not None else None,
            "origin_global_k_val": k_orig,
            "unsupervised_domain_routing_acc": routing_acc,
            "arms": {k: v["summary"] for k, v in arms_out.items()},
            "_arms_raw": arms_out,
        }

    # --- W4-a: Exact Track B3 cross-domain split ---
    b3 = build_b3_antonym_splits()
    b3_test_pairs = [(d["pos"], d["ant"]) for d in b3["test_40"]]
    b3_frames = [d["prefix"] for d in b3["test_40"]]
    w4a = _eval_w4_suite(
        "W4-a CrossDom",
        cal_pairs=b3["cal_60"],
        val_pairs=b3["val_20"],
        test_pairs=b3_test_pairs,
        neut_words=b3["neutral_nouns_40"],
        frames=b3_frames,
    )

    # --- W4-b: 8-Domain Within-Domain Held-Out Antonyms (6 cal / 2 val / 2 test per domain = 48/16/16) ---
    cal_b, val_b, te_b = [], [], []
    cal_d, val_d, te_d = [], [], []
    for di, (dname, plist) in enumerate(W4B_DOMAINS.items()):
        assert len(plist) == 10
        cal_b.extend(plist[:6]); cal_d.extend([di] * 6)
        val_b.extend(plist[6:8]); val_d.extend([di] * 2)
        te_b.extend(plist[8:10]); te_d.extend([di] * 2)

    w4b = _eval_w4_suite(
        "W4-b 8-Domain",
        cal_pairs=cal_b,
        val_pairs=val_b,
        test_pairs=te_b,
        neut_words=b3["neutral_nouns_40"],
        frames=b3_frames,
        cal_doms=np.array(cal_d, dtype=np.int32),
        val_doms=np.array(val_d, dtype=np.int32),
        test_doms=np.array(te_d, dtype=np.int32),
        k_grid=[1, 4, 8],
        r_grid=[1, 2, 3, 4],
    )

    # Family W4 Holm-4 pair-clustered bootstrap contrasts
    c_w4 = [
        ("H-W4.1_w4a_word_affine_vs_origin", paired_bootstrap_ci_p(
            w4a["_arms_raw"]["affine_domain_fiber"]["_word_pair"] - w4a["_arms_raw"]["origin_R_not_global"]["_word_pair"], seed=14041)),
        ("H-W4.2_w4a_sent_affine_vs_delete_I", paired_bootstrap_ci_p(
            w4a["_arms_raw"]["affine_domain_fiber"]["_sent_pair"] - w4a["_arms_raw"]["delete_only_R_eq_I"]["_sent_pair"], seed=14042)),
        ("H-W4.3_w4b_word_affine_vs_origin", paired_bootstrap_ci_p(
            w4b["_arms_raw"]["affine_domain_fiber"]["_word_pair"] - w4b["_arms_raw"]["origin_R_not_global"]["_word_pair"], seed=14043)),
        ("H-W4.4_w4b_sent_affine_vs_delete_I", paired_bootstrap_ci_p(
            w4b["_arms_raw"]["affine_domain_fiber"]["_sent_pair"] - w4b["_arms_raw"]["delete_only_R_eq_I"]["_sent_pair"], seed=14044)),
    ]
    # Also report descriptive W4-b vs random_affine_matched!
    w4b_vs_rand = paired_bootstrap_ci_p(
        w4b["_arms_raw"]["affine_domain_fiber"]["_sent_pair"] - w4b["_arms_raw"]["random_affine_matched"]["_sent_pair"], seed=14045
    )
    p_w4_adj = holm_adjust([c[1]["p_raw"] for c in c_w4])
    for (cname, crec), padj in zip(c_w4, p_w4_adj):
        crec["p_holm4"] = float(padj)
        crec["pass"] = bool(padj < 0.05 and crec["mean_diff"] > 0.0)
        print(f"  {cname:36s}: diff={crec['mean_diff']:+.5f} [{crec['ci95_lo']:+.5f}, {crec['ci95_hi']:+.5f}], p_holm4={padj:.4f} -> {'PASS' if crec['pass'] else 'NULL/NEG'}", flush=True)
    print(f"  (W4-b sent affine vs random_affine_matched: diff={w4b_vs_rand['mean_diff']:+.5f}, p_raw={w4b_vs_rand['p_raw']:.4f})", flush=True)

    return {
        "w4a_cross_domain": {k: v for k, v in w4a.items() if k != "_arms_raw"},
        "w4b_within_8domain": {k: v for k, v in w4b.items() if k != "_arms_raw"},
        "w4b_sent_vs_random_affine_diag": w4b_vs_rand,
        "contrasts_holm4": {k: v for k, v in c_w4},
    }


# =============================================================================
# PILLAR W5 — CONTRASTIVE DARK-KNOWLEDGE TRAJECTORY SEPARATION & SU(2) LOHE
# =============================================================================


def run_pillar_w5(U64: np.ndarray) -> Dict[str, Any]:
    print("\n=== [Pillar W5] Wave 14 Thm 5 Contrastive Dark-Knowledge Basins (Real 50K S^127 + Exact S^3 ~= SU(2)) ===", flush=True)
    # 1. Exact S^3 ~= SU(2) analytical verification across 20 random overlaps c in [0.45, 0.85]
    rng_su2 = np.random.default_rng(14050)
    su2_max_energy_err = 0.0
    su2_max_slope_err = 0.0
    su2_max_bias_err = 0.0
    for _ in range(40):
        c = float(rng_su2.uniform(0.45, 0.85))
        s = math.sqrt(1.0 - c * c)
        alpha = float(rng_su2.uniform(c * c + 0.05, min(2.0, 1.0 / (c * c) - 0.05)))
        qp = np.array([1.0, 0.0, 0.0, 0.0])
        qe = np.array([c, s, 0.0, 0.0])
        # Exact energy gap = ((1 + alpha)/2) * (1 - c^2)
        gap_num = float(contrastive_basin_energy(qe, qp, qe, alpha) - contrastive_basin_energy(qp, qp, qe, alpha))
        gap_th = 0.5 * (1.0 + alpha) * (1.0 - c * c)
        su2_max_energy_err = max(su2_max_energy_err, abs(gap_num - gap_th))
        # Exact interior geodesic slope at midpoint theta = 0.5 * arccos(c)
        th = 0.5 * math.acos(c)
        u_perp = np.array([s, -c, 0.0, 0.0])  # unit tangent at qe pointing toward qp
        z_th = math.cos(th) * qe + math.sin(th) * u_perp
        dz_th = -math.sin(th) * qe + math.cos(th) * u_perp
        F_th = contrastive_spherical_gradient_force(z_th, qp, qe, alpha)
        slope_num = -float(np.dot(F_th, dz_th))  # dE/dtheta
        # Analytical dE/dtheta for z(theta): z.qp = cos(arccos(c) - theta), z.qe = cos(theta)
        th0 = math.acos(c)
        slope_th = -math.cos(th0 - th) * math.sin(th0 - th) - alpha * math.cos(th) * math.sin(th)
        su2_max_slope_err = max(su2_max_slope_err, abs(slope_num - slope_th))
        # Target bias at qp: F_tan(qp) along unit tangent pointing AWAY from qe equals +alpha * c * s
        F_pos = contrastive_spherical_gradient_force(qp, qp, qe, alpha)
        u_away = np.array([0.0, -1.0, 0.0, 0.0])
        su2_max_bias_err = max(su2_max_bias_err, abs(float(np.dot(F_pos, u_away)) - alpha * c * s))

    su2_max_err = max(su2_max_energy_err, su2_max_slope_err, su2_max_bias_err)
    print(f"  [W5 S^3 ~= SU(2)] Exact Wave 14 Thm 5 max analytical err = {su2_max_err:.3e} (< 1e-13)", flush=True)

    # 2. Real 50K S^127 high-overlap multi-step branching trajectories (val seeds 63901..63905 -> test seeds 64001..64020)
    active_ids = np.flatnonzero(np.linalg.norm(U64, axis=1) > 1e-12)
    # Sample a clean pool of 4,000 active 50K words to find real high-overlap semantic neighbors c in [0.45, 0.85]
    rng_pool = np.random.default_rng(14051)
    pool_ids = rng_pool.choice(active_ids, size=4000, replace=False)
    U_pool = row_l2_normalize(U64[pool_ids])
    S_pool = U_pool @ U_pool.T
    np.fill_diagonal(S_pool, -1.0)

    # Pre-mine all real high-overlap pairs (z_pos, z_err) with c in [0.45, 0.85]
    real_pairs: List[Tuple[int, int, float]] = []
    for i in range(len(pool_ids)):
        cands = np.flatnonzero((S_pool[i] >= 0.45) & (S_pool[i] <= 0.85))
        if len(cands) > 0:
            j = int(cands[int(rng_pool.integers(0, len(cands)))])
            real_pairs.append((i, j, float(S_pool[i, j])))
    assert len(real_pairs) >= 1000, f"Only found {len(real_pairs)} real high-overlap pairs."

    def _eval_seed(sd: int, alpha_mode: str, gold_frac: float = 0.5) -> Dict[str, float]:
        rng = np.random.default_rng(sd)
        n_traj = 60
        n_steps_sym = 5
        branch_ok = []
        mid_halluc = []
        trans_repel = []
        final_cos_pos = []

        for _ in range(n_traj):
            traj_ok = True
            for _ in range(n_steps_sym):
                pi = int(rng.integers(0, len(real_pairs)))
                i_p, j_e, c_val = real_pairs[pi]
                zp = U_pool[i_p]
                ze = U_pool[j_e]
                if alpha_mode == "uncurated_alpha_neg1":
                    alpha = -1.0
                elif alpha_mode == "positive_only_alpha_0":
                    alpha = 0.0
                elif alpha_mode == "sub_window":
                    alpha = 0.5 * (c_val ** 2)
                elif alpha_mode == "goldilocks_val":
                    # Calibrated inside (c^2, 1.0]: c^2 + gold_frac * (1.0 - c^2)
                    alpha = (c_val ** 2) + gold_frac * (1.0 - c_val ** 2)
                else:  # over_window
                    alpha = (1.0 / (c_val ** 2)) + 1.0

                # Test 1: Midpoint hallucination check (does E(m_unit) < E(z_pos)?)
                m_u = (zp + ze) / np.linalg.norm(zp + ze)
                e_p = float(contrastive_basin_energy(zp, zp, ze, alpha))
                e_m = float(contrastive_basin_energy(m_u, zp, ze, alpha))
                mid_halluc.append(1.0 if e_m < e_p - 1e-12 else 0.0)

                # Test 2: Near-miss ambiguous query starting near ze with small transverse noise + tiny zp component
                # (mirrors an ambiguous symbolic step sitting close to a plausible error branch!)
                w_trans = rng.standard_normal(128)
                w_trans -= np.dot(w_trans, zp) * zp
                w_trans -= np.dot(w_trans, ze) * ze
                w_trans /= max(np.linalg.norm(w_trans), 1e-12)
                z0 = row_l2_normalize((0.80 * ze + 0.12 * zp + 0.35 * w_trans)[None, :])[0]

                rel = contrastive_spherical_relaxation(z0, zp, ze, alpha=alpha, step_size=0.18, n_steps=45)
                zf = rel["z_final"]
                cp = float(np.dot(zf, zp))
                ce = float(np.dot(zf, ze))
                # Transverse error repulsion check: did energy of ze become > 0 and final state prefer zp over ze?
                e_err = float(contrastive_basin_energy(ze, zp, ze, alpha))
                trans_repel.append(1.0 if (e_err > 0.0 and cp > ce) else 0.0)
                if cp <= ce + 0.02:
                    traj_ok = False
                final_cos_pos.append(cp)
            branch_ok.append(1.0 if traj_ok else 0.0)

        return {
            "multistep_branch_acc": float(np.mean(branch_ok)),
            "midpoint_halluc_rate": float(np.mean(mid_halluc)),
            "transverse_repel_rate": float(np.mean(trans_repel)),
            "final_cos_pos": float(np.mean(final_cos_pos)),
        }

    # Strictly val-calibrate gold_frac in {0.25, 0.50, 0.75, 1.00} on val seeds 63901..63905
    val_seeds = list(range(63901, 63906))
    best_gf, best_val_score = 0.5, -1e9
    gf_sweep = {}
    for gf in [0.25, 0.50, 0.75, 1.00]:
        v_recs = [_eval_seed(sd, "goldilocks_val", gold_frac=gf) for sd in val_seeds]
        # Maximize branch accuracy + target alignment cosine
        sc = float(np.mean([r["multistep_branch_acc"] + 0.5 * r["final_cos_pos"] for r in v_recs]))
        gf_sweep[str(gf)] = {
            "val_branch_acc": float(np.mean([r["multistep_branch_acc"] for r in v_recs])),
            "val_cos_pos": float(np.mean([r["final_cos_pos"] for r in v_recs])),
            "val_score": sc,
        }
        if sc > best_val_score:
            best_val_score, best_gf = sc, gf
    print(f"  [W5 val] Locked gold_frac={best_gf} (sweep={gf_sweep})", flush=True)

    # Evaluate all 5 regimes on 20 fresh confirmatory seeds 64001..64020
    test_seeds = list(range(64001, 64021))
    regimes = ["uncurated_alpha_neg1", "positive_only_alpha_0", "sub_window", "goldilocks_val", "over_window"]
    per_reg: Dict[str, Dict[str, List[float]]] = {
        rg: {"acc": [], "halluc": [], "repel": [], "cos_pos": []} for rg in regimes
    }
    for rg in regimes:
        for sd in test_seeds:
            r = _eval_seed(sd, rg, gold_frac=best_gf)
            per_reg[rg]["acc"].append(r["multistep_branch_acc"])
            per_reg[rg]["halluc"].append(r["midpoint_halluc_rate"])
            per_reg[rg]["repel"].append(r["transverse_repel_rate"])
            per_reg[rg]["cos_pos"].append(r["final_cos_pos"])
        print(
            f"  [W5 TEST {rg:24s}] 5-step_acc={100*np.mean(per_reg[rg]['acc']):5.1f}% | "
            f"halluc={100*np.mean(per_reg[rg]['halluc']):5.1f}% | repel={100*np.mean(per_reg[rg]['repel']):5.1f}% | "
            f"cos(z_fin,z+)={np.mean(per_reg[rg]['cos_pos']):.4f}",
            flush=True,
        )

    c_w5 = [
        ("H-W5.1_pos_only_vs_uncurated_acc", paired_wilcoxon_20(np.array(per_reg["positive_only_alpha_0"]["acc"]), np.array(per_reg["uncurated_alpha_neg1"]["acc"]))),
        ("H-W5.2_goldilocks_vs_pos_only_acc", paired_wilcoxon_20(np.array(per_reg["goldilocks_val"]["acc"]), np.array(per_reg["positive_only_alpha_0"]["acc"]))),
        ("H-W5.3_goldilocks_vs_over_cos_pos", paired_wilcoxon_20(np.array(per_reg["goldilocks_val"]["cos_pos"]), np.array(per_reg["over_window"]["cos_pos"]))),
        ("H-W5.4_su2_exact_match_lt_1e13", {"max_err": su2_max_err, "pass_exact": bool(su2_max_err < 1e-13), "p_raw": 0.0}),
    ]
    # Holm-3 over the 3 statistical tests + exact assertion H-W5.4
    p_w5_adj = holm_adjust([c[1]["p_raw"] for c in c_w5[:3]])
    for (cname, crec), padj in zip(c_w5[:3], p_w5_adj):
        crec["p_holm3"] = float(padj)
        crec["pass"] = bool(padj < 0.05 and crec["mean_gain"] > 0.0)
        print(f"  {cname:36s}: gain={crec['mean_gain']:+.5f} ({crec['wins']}/{crec['ties']}/{crec['losses']}), p_holm3={padj:.3e} -> {'PASS' if crec['pass'] else 'NULL'}", flush=True)
    c_w5[3][1]["pass"] = c_w5[3][1]["pass_exact"]
    print(f"  H-W5.4_su2_exact_match_lt_1e13      : max_err={su2_max_err:.3e} -> {'PASS' if c_w5[3][1]['pass'] else 'FAIL'}", flush=True)

    return {
        "su2_exact_audit": {
            "max_energy_err": su2_max_energy_err,
            "max_slope_err": su2_max_slope_err,
            "max_target_bias_err": su2_max_bias_err,
            "max_err": su2_max_err,
        },
        "n_real_50k_high_overlap_pairs": len(real_pairs),
        "val_gold_frac_locked": best_gf,
        "val_gold_frac_sweep": gf_sweep,
        "regimes": {
            rg: {
                "multistep_branch_acc_mean": float(np.mean(per_reg[rg]["acc"])),
                "midpoint_halluc_rate_mean": float(np.mean(per_reg[rg]["halluc"])),
                "transverse_repel_rate_mean": float(np.mean(per_reg[rg]["repel"])),
                "final_cos_pos_mean": float(np.mean(per_reg[rg]["cos_pos"])),
                "per_seed_acc": per_reg[rg]["acc"],
                "per_seed_cos_pos": per_reg[rg]["cos_pos"],
            }
            for rg in regimes
        },
        "contrasts_holm3_plus_exact": {k: v for k, v in c_w5},
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"[Wave 14 W3/W4/W5] Strictly CPU float64 starting (UTC {datetime.now(timezone.utc).isoformat()})", flush=True)
    atlas_path = CACHE_DIR / "cc_dirjw_p05_80st_s911.npz"
    atlas = np.load(atlas_path)
    U64 = row_l2_normalize(atlas["U_out"].astype(np.float64))
    W64 = row_l2_normalize(atlas["W_in"].astype(np.float64))
    gpt2_tok = AutoTokenizer.from_pretrained(str(GPT2_SNAP), local_files_only=True)

    w3a = run_pillar_w3a(U64, W64, gpt2_tok)
    w3b = run_pillar_w3b()

    # Family W3 Holm-6 contrasts
    print("\n--- [Family W3 Holm-6 Confirmatory Contrasts] ---", flush=True)
    v_d2 = w3a["_vecs"]["test_d2"]
    c_w3 = [
        ("H-W3.1_d2_npd_vs_span_del", paired_bootstrap_ci_p(v_d2["wave14_subspace_factored_npd_cos"]["joint_in"] - v_d2["ctrl_span_deletion_only"]["joint_in"], seed=14031)),
        ("H-W3.2_d2_npd_vs_2vec_flat", paired_bootstrap_ci_p(v_d2["wave14_subspace_factored_npd_cos"]["joint_in"] - v_d2["ctrl_2vec_flat_procrustes"]["joint_in"], seed=14032)),
        ("H-W3.3_d2_mahal_vs_asym_40w", paired_bootstrap_ci_p(v_d2["wave14_subspace_factored_npd_mahal"]["mean_40way"] - v_d2["ctrl_asym_whitened_collapse"]["mean_40way"], seed=14033)),
        ("H-W3.4_L8_factored_vs_contractive", paired_wilcoxon_20(w3b["_acc_L8"]["subspace_factored_orth_O16"], w3b["_acc_L8"]["single_vec_contractive"])),
        ("H-W3.5_L8_factored_vs_ridge_acc", paired_wilcoxon_20(w3b["_acc_L8"]["subspace_factored_orth_O16"], w3b["_acc_L8"]["unconstrained_ridge"])),
        ("H-W3.6_L8_factored_vs_abelian_norm", paired_wilcoxon_20(w3b["_acc_L8"]["subspace_factored_orth_O16"], w3b["_acc_L8"]["commuting_abelian_norm"])),
    ]
    p_w3_adj = holm_adjust([c[1]["p_raw"] for c in c_w3])
    for (cname, crec), padj in zip(c_w3, p_w3_adj):
        crec["p_holm6"] = float(padj)
        gain_v = crec.get("mean_diff", crec.get("mean_gain", 0.0))
        crec["pass"] = bool(padj < 0.05 and gain_v > 0.0)
        print(f"  {cname:36s}: gain={gain_v:+.5f}, p_holm6={padj:.4e} -> {'PASS' if crec['pass'] else 'NULL'}", flush=True)

    # Also record L8 L2 error Wilcoxon for H-W3.5 completeness
    w3b_ridge_err = paired_wilcoxon_20(w3b["_err_L8"]["subspace_factored_orth_O16"], w3b["_err_L8"]["unconstrained_ridge"], higher_is_better=False)

    w4 = run_pillar_w4(U64, W64, gpt2_tok)
    w5 = run_pillar_w5(U64)

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": float(time.perf_counter() - t0),
        "device": "cpu_float64_only",
        "provenance": {
            "preregistration_sha256": sha256_file(PREREG_MD),
            "preregistration_git_commit": "7c2a7579b4be3944d589cb03d69e4d21e173d50d",
            "wave14_module_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "wave14_continuous_fiber.py"),
            "script_sha256": sha256_file(Path(__file__)),
            "atlas_cache_sha256": sha256_file(atlas_path),
            "track_b_probes_sha256": sha256_file(ROOT / "track_b_probes.py"),
        },
        "pillar_w3a_real_50k_english": {k: v for k, v in w3a.items() if k != "_vecs"},
        "pillar_w3b_multistep_depth8": {k: v for k, v in w3b.items() if not k.startswith("_")},
        "pillar_w3b_L8_ridge_l2_err_wilcoxon": w3b_ridge_err,
        "pillar_w3_contrasts_holm6": {k: v for k, v in c_w3},
        "pillar_w4_affine_reflection": w4,
        "pillar_w5_contrastive_basins": w5,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[Wave 14 W3/W4/W5] DONE in {time.perf_counter() - t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

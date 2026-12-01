#!/usr/bin/env python3
"""
Empirical Benchmark (v2.0.0 — Fable 5.2 Round-1 P1-1..P1-5 & P2 Remediation):
Pure-Physics Zero-NN Living Knowledge & Surprise Engine (`LivingPlatonicManifold`)
on Real 5-LLM World Graph + Real 2D ChEMBL FDA Drugs
==================================================================================

Single-thread pinned, PYTHONHASHSEED-invariant CPU benchmark (zero neural networks,
zero backpropagation) closing all Round-1 Fable 5.2 audit findings:
  - P1-1: Deterministic sorted vocabulary + stable mergesort k-NN construction
          (`build_train_only_blocks_sym_loo_deterministic`), eliminating Python
          per-process hash-seed drift (verified bit-identical across hash seeds).
  - P1-2 & P2-5: True stream-position-matched ID decay control across 150 random
          stream permutations (reporting mean ± SE and matched stream positions) +
          per-permutation static-vs-online AUROC paired delta (mean ± SE).
  - P1-3: Adds strong chart-matched randomized `leverage_sampling_zp64` (10 seeds)
          and `kmeanspp_zp64` D^2 diversity sampling (10 seeds) on the exact `Zp64`
          chart alongside `random_uniform` and `farthest_point_cosine` in the unified
          Holm-20 primary family; retains deterministic top-k leverage explicitly as
          known-weak secondary controls.
  - P1-4 & P2-13: Records `effective_dim`, true `active_rank`, and exact isolated
          query counts (`n_isolated_ho`) per fold and in Gate 0.
  - P2-1, P2-2, P2-3, P2-4, P2-14:
      * Records exact `d_eff = min(64, N - 1)` for Protocol B2 and marks Protocol B1
        `N < 64` as underdetermined (`N < d_proj`).
      * Adds empirical OOD ablation separating `raw_kernel_novelty`, pre-degree-norm
        k-NN affinity (`raw_knn_degree_novelty`), and pre-sphere-norm Resolvent radius
        (`prenorm_resolvent_radius_novelty`).
      * Computes exact Spearman rho between subset log-det volume and Top-10 across
        all methods at each budget.
      * Computes unrounded macro AUROCs, checks A3 scale invariance on ALL 628 items,
        and uses relative repository paths (zero hard-coded home paths).

Outputs:
  `experiments/zero_nn_e7_frontier/results_living_manifold_surprise_5llm.json`
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import math
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from rdkit import DataStructs, RDLogger
from scipy import sparse
from scipy.linalg import eigh, orthogonal_procrustes
from scipy.stats import rankdata, spearmanr

RDLogger.DisableLog("rdApp.*")

E7_ROOT = Path(__file__).resolve().parent
E6_ROOT = E7_ROOT.parent / "zero_nn_platonic_plm"
PM_ROOT = Path(
    os.environ.get(
        "PLATONIC_MANIFOLDS_ROOT",
        str(E7_ROOT.parents[3] / "coherence-lattice" / "platonic-manifolds"),
    )
)
if not (PM_ROOT / "zero_nn").is_dir():
    # Fallback for workspace sibling layout (<root>/wayfaring/... vs <root>/coherence-lattice/...)
    PM_ROOT = E7_ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds"

sys.path.insert(0, str(E6_ROOT))
sys.path.insert(0, str(E7_ROOT))
sys.path.insert(0, str(PM_ROOT))

import build_e6_v4_manifolds as bv4  # type: ignore
import build_e7_frozen_artifacts as be7  # type: ignore
import run_e6_step0_forensics as s0  # type: ignore
from zero_nn.living_manifold import (
    LivingPlatonicManifold,
    ratio_margin_score,
    select_max_surprise_subset,
)
from zero_nn.nematic_lohe import build_sym_knn_coupling, row_l2_normalize
from zero_nn.procrustes import holm_adjust


# --------------------------------------------------------------------------- #
# Hash-Seed-Deterministic Coupling Builders (Closes P1-1)
# --------------------------------------------------------------------------- #

def compile_ban_regex_deterministic(ban_phrases: Sequence[str]) -> re.Pattern[str] | None:
    """Deterministic regex compilation independent of Python set iteration order."""
    phrases = sorted((p for p in ban_phrases if len(p) >= 3), key=lambda s: (-len(s), s))
    if not phrases:
        return None
    return re.compile(r"\b(?:" + "|".join(re.escape(p) for p in phrases) + r")\b")


def build_train_only_blocks_sym_loo_deterministic(
    entity_features: List[List[str]],
    n_tr: int,
    min_df: int = 2,
    max_df_frac: float = 0.35,
    knn_k: int = 40,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    100% strict train-only, PYTHONHASHSEED-invariant symmetric-LOO coupling blocks.

    Follows the same TF-IDF + symmetric-LOO k-NN construction as
    `bv4.build_train_only_blocks_sym_loo` while sorting vocabulary and per-document
    term frequencies and using stable mergesort for k-NN tie-breaking (note: exact
    k-NN ties on discrete Wikidata features resolve deterministically by index rather
    than hash-dependent argpartition), guaranteeing bit-identical outputs across
    Python hash seeds. Also returns the exact raw TF-IDF cosine matrix `K_raw_at`
    (N x n_tr, self-edges zeroed on train) before k-NN truncation and degree
    normalization.
    """
    N = len(entity_features)
    df_tr: Counter[str] = Counter()
    for i in range(n_tr):
        for f in sorted(set(entity_features[i])):
            df_tr[f] += 1
    max_df = max(min_df + 1, int(max_df_frac * n_tr))
    kept = sorted(f for f, c in df_tr.items() if min_df <= c <= max_df)
    vocab = {f: idx for idx, f in enumerate(kept)}
    V = len(vocab)

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for i, fl in enumerate(entity_features):
        tf = Counter(f for f in fl if f in vocab)
        for f, cnt in sorted(tf.items()):
            w = (1.0 + math.log(cnt)) * math.log((n_tr + 1.0) / (df_tr[f] + 1.0))
            rows.append(i)
            cols.append(vocab[f])
            vals.append(w)

    M = sparse.csr_matrix((vals, (rows, cols)), shape=(N, V), dtype=np.float64)
    rn = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    inv_rn = np.where(rn > 1e-12, 1.0 / np.maximum(rn, 1e-12), 0.0)
    Mn = sparse.diags(inv_rn) @ M
    M_tr = Mn[:n_tr]

    K_tt = np.maximum((M_tr @ M_tr.T).toarray(), 0.0)
    np.fill_diagonal(K_tt, 0.0)
    k_eff = min(int(knn_k), n_tr - 2)
    mask = np.zeros_like(K_tt, dtype=bool)
    idx_tt = np.argsort(-K_tt, axis=1, kind="mergesort")[:, :k_eff]
    mask[np.arange(n_tr)[:, None], idx_tt] = True
    mask = mask | mask.T
    K_tt_s = np.where(mask, K_tt, 0.0)
    deg_tr = K_tt_s.sum(axis=1)
    isq_tr = np.where(deg_tr > 1e-12, 1.0 / np.sqrt(np.maximum(deg_tr, 1e-12)), 0.0)
    Kt_tt = 0.5 * ((K_tt_s * isq_tr[:, None]) * isq_tr[None, :] + ((K_tt_s * isq_tr[:, None]) * isq_tr[None, :]).T)

    K_raw_at = np.maximum((Mn @ M_tr.T).toarray(), 0.0)
    for i in range(n_tr):
        K_raw_at[i, i] = 0.0
    mask_a = np.zeros_like(K_raw_at, dtype=bool)
    idx_a = np.argsort(-K_raw_at, axis=1, kind="mergesort")[:, :k_eff]
    mask_a[np.arange(N)[:, None], idx_a] = True
    K_at_s = np.where(mask_a, K_raw_at, 0.0)
    deg_a = K_at_s.sum(axis=1)
    isq_a = np.where(deg_a > 1e-12, 1.0 / np.sqrt(np.maximum(deg_a, 1e-12)), 0.0)
    Kt_at = (K_at_s * isq_a[:, None]) * isq_tr[None, :]

    iso_tr = int((deg_tr < 1e-12).sum())
    iso_non_tr = int((deg_a[n_tr:] < 1e-12).sum())
    return (
        Kt_tt,
        Kt_at,
        K_raw_at,
        {"V_train": V, "iso_train": iso_tr, "iso_nontrain": iso_non_tr, "deg_tr_mean": round(float(deg_tr.mean()), 3)},
    )


def tokenize_5llm_subset_fail_closed(
    items: List[Dict[str, Any]],
    order: List[int],
    tr_indices: List[int],
    wiki_all: Dict[str, Any],
    wd_all: Dict[str, Any],
    val_labels: Dict[str, str],
) -> Tuple[List[List[str]], List[List[str]]]:
    """Build strictly anchor-only fail-closed Wikipedia & Wikidata token lists for `order`."""
    fc_phrases, fc_stems = s0.build_train_only_banlist(items, tr_indices)
    fc_re = compile_ban_regex_deterministic(sorted(fc_phrases))
    feats_wk: List[List[str]] = []
    feats_wd: List[List[str]] = []
    for idx in order:
        it = items[idx]
        subj = it["subject"]
        wrec = wiki_all.get(subj, {})
        qid = it.get("qid") or wrec.get("qid")
        claims = wd_all.get(qid, {}).get("claims", {}) if qid else {}
        feats_wk.append(
            s0.tokenize_wiki_fail_closed(
                wrec.get("extract", ""),
                wrec.get("categories", []),
                wrec.get("links", []),
                subj,
                fc_phrases,
                fc_stems,
                fc_re,
            )
        )
        f_wd: List[str] = []
        for p_k in sorted(claims.keys()):
            if p_k in s0.FAIL_CLOSED_WD_PROPS:
                continue
            for v in claims[p_k]:
                if v.startswith("Q") and v[1:].isdigit():
                    vl = s0.ascii_fold(val_labels.get(v, ""))
                    if not vl:
                        continue
                    if vl in fc_phrases or (fc_re is not None and fc_re.search(vl)):
                        continue
                    if any(s0.simple_stem(w) in fc_stems for w in re.findall(r"[a-z]{4,}", vl)):
                        continue
                f_wd.append(f"WD:{p_k}={v}")
                if v != "Q5":
                    f_wd.append(f"VAL:{v}")
        feats_wd.append(f_wd)
    return feats_wk, feats_wd


# --------------------------------------------------------------------------- #
# Metric & Statistical Utilities
# --------------------------------------------------------------------------- #

def compute_auroc(scores: np.ndarray, y_pos: np.ndarray) -> float:
    y = np.asarray(y_pos, dtype=bool)
    pos = int(np.sum(y))
    neg = int(np.sum(~y))
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(np.asarray(scores, dtype=np.float64))
    return float((np.sum(ranks[y]) - pos * (pos + 1) / 2.0) / float(pos * neg))


def stratified_cluster_auroc_ci_and_paired_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y_pos: np.ndarray,
    clusters: Sequence[str],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Stratified cluster bootstrap 95% CI + centered-bootstrap two-sided p-value."""
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    y = np.asarray(y_pos, dtype=bool)
    obs_a = compute_auroc(sa, y)
    obs_b = compute_auroc(sb, y)
    obs_diff = obs_a - obs_b

    pos_groups: Dict[str, List[int]] = defaultdict(list)
    neg_groups: Dict[str, List[int]] = defaultdict(list)
    for i, (yi, c) in enumerate(zip(y, clusters)):
        if yi:
            pos_groups[str(c)].append(i)
        else:
            neg_groups[str(c)].append(i)

    pos_keys = sorted(pos_groups.keys())
    neg_keys = sorted(neg_groups.keys())
    shared_clusters = len(set(pos_keys) & set(neg_keys))
    pos_arrs = [np.array(pos_groups[k], dtype=np.int64) for k in pos_keys]
    neg_arrs = [np.array(neg_groups[k], dtype=np.int64) for k in neg_keys]
    Cp, Cn = len(pos_arrs), len(neg_arrs)

    rng = np.random.default_rng(int(seed))
    boot_a = np.empty(n_boot, dtype=np.float64)
    boot_b = np.empty(n_boot, dtype=np.float64)
    boot_d = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        p_sel = rng.integers(0, Cp, size=Cp)
        n_sel = rng.integers(0, Cn, size=Cn)
        idx_p = np.concatenate([pos_arrs[k] for k in p_sel])
        idx_n = np.concatenate([neg_arrs[k] for k in n_sel])
        idx = np.concatenate([idx_p, idx_n])
        yb = np.concatenate([np.ones(len(idx_p), dtype=bool), np.zeros(len(idx_n), dtype=bool)])
        aa = compute_auroc(sa[idx], yb)
        ab = compute_auroc(sb[idx], yb)
        boot_a[bi] = aa
        boot_b[bi] = ab
        boot_d[bi] = aa - ab

    centered = boot_d - np.mean(boot_d)
    p_two = float((1 + np.sum(np.abs(centered) >= abs(obs_diff))) / float(n_boot + 1))

    return {
        "auroc_a": round(obs_a, 4),
        "auroc_b": round(obs_b, 4),
        "delta": round(obs_diff, 4),
        "ci95_a": [round(float(np.quantile(boot_a, 0.025)), 4), round(float(np.quantile(boot_a, 0.975)), 4)],
        "ci95_b": [round(float(np.quantile(boot_b, 0.025)), 4), round(float(np.quantile(boot_b, 0.975)), 4)],
        "ci95_delta": [round(float(np.quantile(boot_d, 0.025)), 4), round(float(np.quantile(boot_d, 0.975)), 4)],
        "p_two_sided": round(p_two, 6),
        "n_pos_clusters": Cp,
        "n_neg_clusters": Cn,
        "n_shared_stratum_clusters": shared_clusters,
        "low_cluster_warning": bool(Cp < 15),
    }


def cluster_signflip_two_sided(
    a: np.ndarray,
    b: np.ndarray,
    clusters: Sequence[str],
    n_perm: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Paired cluster-level two-sided sign-flip test + cluster bootstrap 95% CI (in pp)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    uniq = sorted(set(clusters))
    c_idx = [np.array([i for i, c in enumerate(clusters) if c == u], dtype=np.int64) for u in uniq]
    w = np.array([len(ix) for ix in c_idx], dtype=np.float64)
    w /= w.sum()
    diff_c = np.array([float(aa[ix].mean() - bb[ix].mean()) for ix in c_idx], dtype=np.float64)
    obs = float(np.sum(w * diff_c))
    C = len(uniq)

    rng_b = np.random.default_rng(int(seed))
    boots = np.empty(n_perm, dtype=np.float64)
    for bi in range(n_perm):
        sel = rng_b.integers(0, C, size=C)
        wb = w[sel]
        wb /= wb.sum()
        boots[bi] = float(np.sum(wb * diff_c[sel]))

    rng_p = np.random.default_rng(int(seed) + 10007)
    signs = rng_p.choice([-1.0, 1.0], size=(n_perm, C))
    perms = (signs * (w[None, :] * diff_c[None, :])).sum(axis=1)
    p_two = float((1 + np.sum(np.abs(perms) >= abs(obs))) / float(n_perm + 1))

    return {
        "n_clusters": C,
        "mean_a": round(float(aa.mean()), 4),
        "mean_b": round(float(bb.mean()), 4),
        "diff_pp": round(obs * 100.0, 2),
        "ci95_pp": [
            round(float(np.quantile(boots, 0.025)) * 100.0, 2),
            round(float(np.quantile(boots, 0.975)) * 100.0, 2),
        ],
        "p_two_sided": round(p_two, 6),
    }


# --------------------------------------------------------------------------- #
# Engine Invariant & Throughput Gate
# --------------------------------------------------------------------------- #

def run_engine_invariants_and_throughput(
    Kt_tt: np.ndarray,
    Kt_ho: np.ndarray,
    dim: int = 256,
) -> Dict[str, Any]:
    """Verify exact 0.0 anchor/batch-inter-query drift, FP64 telescoping, and interleaved throughput."""
    eng = LivingPlatonicManifold(dim=dim, geometry="tikhonov_resolvent", eps0=1.0, delta=0.5, eta=0.05)
    t_fit0 = time.perf_counter()
    eng.fit_anchors(Kt_tt)
    fit_sec = time.perf_counter() - t_fit0

    Z_anc_orig = eng.Z_anchors.copy()
    K_pert = Kt_ho.copy()
    K_pert[0] = np.roll(K_pert[0], 13) * 0.5

    drift_report: Dict[str, Dict[str, float]] = {}
    for mode in ("frozen_resolvent", "frozen_burg_ode", "frozen_nematic_ode"):
        eng.reset_surprise_state()
        r0 = eng.ingest_batch(Kt_ho, mode=mode, update_surprise_state=True)
        anc_drift = float(np.max(np.abs(eng.Z_anchors - Z_anc_orig)))
        eng.reset_surprise_state()
        r1 = eng.ingest_batch(K_pert, mode=mode, update_surprise_state=False)
        iq_drift = float(np.max(np.abs(r0.embeddings[1:] - r1.embeddings[1:])))
        assert anc_drift == 0.0, f"Nonzero anchor drift in {mode}: {anc_drift}"
        assert iq_drift == 0.0, f"Nonzero inter-query drift in {mode}: {iq_drift}"
        drift_report[mode] = {
            "anchor_drift": anc_drift,
            "batch_inter_query_drift": iq_drift,
        }

    eng.reset_surprise_state()
    res_full = eng.ingest_batch(Kt_ho, mode="frozen_resolvent", update_surprise_state=True)
    inv = eng.verify_precision_invariants(res_full.embeddings)
    assert inv["logdet_abs_error"] < 1e-12
    assert inv["inverse_fro_error"] < 1e-12

    n_ho = Kt_ho.shape[0]
    timings: Dict[str, List[float]] = {
        "frozen_resolvent_single_ms_per_item": [],
        "frozen_resolvent_batch_ms_per_item": [],
        "frozen_burg_ode_batch_ms_per_item": [],
        "frozen_nematic_ode_batch_ms_per_item": [],
    }
    n_single = min(200, n_ho)
    for _ in range(5):
        eng.reset_surprise_state()
        t0 = time.perf_counter()
        for i in range(n_single):
            eng.ingest(Kt_ho[i], mode="frozen_resolvent", update_surprise_state=True)
        timings["frozen_resolvent_single_ms_per_item"].append((time.perf_counter() - t0) * 1000.0 / n_single)

        eng.reset_surprise_state()
        t0 = time.perf_counter()
        eng.ingest_batch(Kt_ho, mode="frozen_resolvent", update_surprise_state=True)
        timings["frozen_resolvent_batch_ms_per_item"].append((time.perf_counter() - t0) * 1000.0 / n_ho)

        eng.reset_surprise_state()
        t0 = time.perf_counter()
        eng.ingest_batch(Kt_ho[:100], mode="frozen_burg_ode", update_surprise_state=True)
        timings["frozen_burg_ode_batch_ms_per_item"].append((time.perf_counter() - t0) * 1000.0 / 100.0)

        eng.reset_surprise_state()
        t0 = time.perf_counter()
        eng.ingest_batch(Kt_ho[:100], mode="frozen_nematic_ode", update_surprise_state=True)
        timings["frozen_nematic_ode_batch_ms_per_item"].append((time.perf_counter() - t0) * 1000.0 / 100.0)

    return {
        "n_anchors": int(Kt_tt.shape[0]),
        "n_streamed": int(n_ho),
        "dim": int(dim),
        "active_rank": int(eng.active_rank),
        "n_isolated_ho": int(np.sum(res_full.isolated_mask)),
        "fit_sec": round(fit_sec, 4),
        "drift_gates": drift_report,
        "precision_invariants_fp64": {
            "logdet_0": round(eng.logdet_0, 6),
            "total_logdet_gain": round(res_full.total_surprise, 6),
            "logdet_abs_error": float(f"{inv['logdet_abs_error']:.3e}"),
            "inverse_fro_error": float(f"{inv['inverse_fro_error']:.3e}"),
        },
        "throughput_median_of_5": {
            k: {
                "median_ms_per_item": round(float(np.median(v)), 4),
                "min_ms_per_item": round(float(np.min(v)), 4),
                "max_ms_per_item": round(float(np.max(v)), 4),
            }
            for k, v in timings.items()
        },
    }


# --------------------------------------------------------------------------- #
# Experiment A — Novel-Domain / Novel-Class Surprise Detection
# --------------------------------------------------------------------------- #

def _sm_online_surprises_fast(Z_stream: np.ndarray, P_init: np.ndarray) -> np.ndarray:
    """Exact Sherman-Morrison causal streaming recursion on frozen embeddings Z_stream."""
    P = P_init.copy()
    B = Z_stream.shape[0]
    surprises = np.empty(B, dtype=np.float64)
    for t in range(B):
        zt = Z_stream[t]
        u = P @ zt
        q = max(float(np.dot(zt, u)), 0.0)
        surprises[t] = math.log1p(q)
        P = P - np.outer(u, u) / (1.0 + q)
        P = 0.5 * (P + P.T)
    return surprises


def _position_matched_id_indices(
    ood_win_pos: np.ndarray,
    id_pos: np.ndarray,
) -> np.ndarray:
    """Select all ID stream positions inside [min(ood_win_pos), max(ood_win_pos)] (nearest fallback if empty)."""
    lo, hi = int(ood_win_pos[0]), int(ood_win_pos[-1])
    in_win = id_pos[(id_pos >= lo) & (id_pos <= hi)]
    if len(in_win) > 0:
        return in_win
    # Fallback: pick nearest ID item to each OOD position in the window
    nearest = [id_pos[int(np.argmin(np.abs(id_pos - p)))] for p in ood_win_pos]
    return np.unique(np.array(nearest, dtype=np.int64))


def evaluate_surprise_fold(
    fold_name: str,
    Kt_tt: np.ndarray,
    Kt_ho: np.ndarray,
    Kraw_ho: np.ndarray,
    y_ood: np.ndarray,
    clusters: List[str],
    dim: int,
    knn_k_raw: int,
    n_online_perms: int = 150,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """
    Evaluate all surprise & novelty baselines on one strictly-isolated holdout fold.
    Returns (fold_json_dict, unrounded_auroc_dict).
    """
    y = np.asarray(y_ood, dtype=bool)
    n_ho = len(y)
    n_ood = int(np.sum(y))
    n_id = int(np.sum(~y))

    scores: Dict[str, np.ndarray] = {}
    Z_anc_ref = None
    Z_ho_ref = None
    P_op_ref = None
    active_rank_ref = 0
    n_iso_id = 0
    n_iso_ood = 0
    fp64_inv: Dict[str, float] = {}
    online_diag: Dict[str, Any] = {}

    for eps_lbl, eps0 in (("sm_static_eps01", 0.1), ("sm_static_eps1", 1.0), ("sm_static_eps10", 10.0)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            eng = LivingPlatonicManifold(dim=dim, geometry="tikhonov_resolvent", eps0=eps0, delta=0.5, eta=0.05)
            eng.fit_anchors(Kt_tt)
        res_st = eng.ingest_batch(Kt_ho, mode="frozen_resolvent", update_surprise_state=False)
        scores[eps_lbl] = res_st.surprises

        if eps0 == 1.0:
            Z_anc_ref = eng.Z_anchors.copy()
            Z_ho_ref = res_st.embeddings.copy()
            assert eng.P_op is not None
            P_op_ref = eng.P_op.copy()
            active_rank_ref = eng.active_rank
            n_iso_id = int(np.sum(res_st.isolated_mask[~y]))
            n_iso_ood = int(np.sum(res_st.isolated_mask[y]))

            # P1-2 & P2-5: 150 random stream permutations with TRUE stream-position-matched ID control
            k_tail = min(20, max(5, n_ood // 2))
            k_head = min(10, max(3, n_ood // 3))
            k_head5 = min(5, n_ood)

            perm_aurocs = np.empty(n_online_perms, dtype=np.float64)
            perm_static_minus_online = np.empty(n_online_perms, dtype=np.float64)
            auroc_static = compute_auroc(res_st.surprises, y)

            ood_first5_l = np.empty(n_online_perms, dtype=np.float64)
            ood_head_l = np.empty(n_online_perms, dtype=np.float64)
            ood_tail_l = np.empty(n_online_perms, dtype=np.float64)
            id_head_l = np.empty(n_online_perms, dtype=np.float64)
            id_tail_l = np.empty(n_online_perms, dtype=np.float64)
            did_l = np.empty(n_online_perms, dtype=np.float64)
            pos_ood_head_l = np.empty(n_online_perms, dtype=np.float64)
            pos_id_head_l = np.empty(n_online_perms, dtype=np.float64)
            pos_ood_tail_l = np.empty(n_online_perms, dtype=np.float64)
            pos_id_tail_l = np.empty(n_online_perms, dtype=np.float64)

            P_init = eng.P_init.copy()
            for pi in range(n_online_perms):
                rng = np.random.default_rng(1000 + pi)
                perm = rng.permutation(n_ho)
                if pi == 0:
                    eng.reset_surprise_state()
                    res_on0 = eng.ingest_batch(Kt_ho[perm], mode="frozen_resolvent", update_surprise_state=True)
                    inv = eng.verify_precision_invariants(res_on0.embeddings)
                    assert inv["logdet_abs_error"] < 1e-12
                    assert inv["inverse_fro_error"] < 1e-12
                    fp64_inv = {
                        "logdet_abs_error": float(f"{inv['logdet_abs_error']:.3e}"),
                        "inverse_fro_error": float(f"{inv['inverse_fro_error']:.3e}"),
                    }
                    s_on = _sm_online_surprises_fast(Z_ho_ref[perm], P_init)
                    assert float(np.max(np.abs(s_on - res_on0.surprises))) == 0.0
                else:
                    s_on = _sm_online_surprises_fast(Z_ho_ref[perm], P_init)

                ys = y[perm]
                a_on = compute_auroc(s_on, ys)
                perm_aurocs[pi] = a_on
                perm_static_minus_online[pi] = auroc_static - a_on

                ood_pos = np.where(ys)[0]
                id_pos = np.where(~ys)[0]
                h_ood = ood_pos[:k_head]
                t_ood = ood_pos[-k_tail:]
                h_id = _position_matched_id_indices(h_ood, id_pos)
                t_id = _position_matched_id_indices(t_ood, id_pos)

                oh = float(np.mean(s_on[h_ood]))
                ot = float(np.mean(s_on[t_ood]))
                ih = float(np.mean(s_on[h_id]))
                it_ = float(np.mean(s_on[t_id]))

                ood_first5_l[pi] = float(np.mean(s_on[ood_pos[:k_head5]]))
                ood_head_l[pi] = oh
                ood_tail_l[pi] = ot
                id_head_l[pi] = ih
                id_tail_l[pi] = it_
                did_l[pi] = (oh - ot) - (ih - it_)
                pos_ood_head_l[pi] = float(np.mean(h_ood))
                pos_id_head_l[pi] = float(np.mean(h_id))
                pos_ood_tail_l[pi] = float(np.mean(t_ood))
                pos_id_tail_l[pi] = float(np.mean(t_id))

            se_factor = math.sqrt(float(n_online_perms))
            online_diag = {
                "n_stream_perms": int(n_online_perms),
                "auroc_mean": round(float(np.mean(perm_aurocs)), 4),
                "auroc_sd": round(float(np.std(perm_aurocs, ddof=1)), 4),
                "static_minus_online_auroc_mean": round(float(np.mean(perm_static_minus_online)), 4),
                "static_minus_online_auroc_se": round(float(np.std(perm_static_minus_online, ddof=1) / se_factor), 4),
                "frac_perms_static_gt_online": round(float(np.mean(perm_static_minus_online > 0.0)), 4),
                "k_head5": int(k_head5),
                "k_head": int(k_head),
                "k_tail": int(k_tail),
                "ood_first5_mean": round(float(np.mean(ood_first5_l)), 4),
                "ood_head_mean": round(float(np.mean(ood_head_l)), 4),
                "ood_tail_mean": round(float(np.mean(ood_tail_l)), 4),
                "ood_decay_ratio": round(float(np.mean(ood_head_l) / max(float(np.mean(ood_tail_l)), 1e-12)), 3),
                "id_pos_matched_head_mean": round(float(np.mean(id_head_l)), 4),
                "id_pos_matched_tail_mean": round(float(np.mean(id_tail_l)), 4),
                "id_pos_matched_decay_ratio": round(float(np.mean(id_head_l) / max(float(np.mean(id_tail_l)), 1e-12)), 3),
                "did_pos_matched_mean": round(float(np.mean(did_l)), 4),
                "did_pos_matched_se": round(float(np.std(did_l, ddof=1) / se_factor), 4),
                "did_pos_matched_sd": round(float(np.std(did_l, ddof=1)), 4),
                "mean_stream_pos_ood_head": round(float(np.mean(pos_ood_head_l)), 1),
                "mean_stream_pos_id_head": round(float(np.mean(pos_id_head_l)), 1),
                "mean_stream_pos_ood_tail": round(float(np.mean(pos_ood_tail_l)), 1),
                "mean_stream_pos_id_tail": round(float(np.mean(pos_id_tail_l)), 1),
            }

    assert Z_anc_ref is not None and Z_ho_ref is not None and P_op_ref is not None
    S_cos = Z_ho_ref @ Z_anc_ref.T
    k_nn = min(10, Z_anc_ref.shape[0])
    scores["max_cosine_novelty"] = 1.0 - np.max(S_cos, axis=1)
    scores["mean_knn10_novelty"] = 1.0 - np.mean(np.partition(S_cos, -k_nn, axis=1)[:, -k_nn:], axis=1)
    scores["raw_kernel_novelty"] = 1.0 - np.max(Kraw_ho, axis=1)

    # P2-3 Ablation: isolate where OOD signal drops (raw k-NN degree vs pre-sphere-norm radius!)
    k_eff = min(int(knn_k_raw), Kraw_ho.shape[1])
    raw_knn_deg = np.sum(np.partition(Kraw_ho, -k_eff, axis=1)[:, -k_eff:], axis=1)
    scores["raw_knn_degree_novelty"] = -raw_knn_deg
    prenorm_radius = np.linalg.norm(Kt_ho @ P_op_ref, axis=1)
    scores["prenorm_resolvent_radius_novelty"] = -prenorm_radius

    raw_aurocs = {m: compute_auroc(sc, y) for m, sc in scores.items()}
    raw_aurocs["sm_online_eps1_perm150_mean"] = float(online_diag["auroc_mean"])
    aurocs_rounded = {m: round(v, 4) for m, v in raw_aurocs.items()}

    # Primary static cluster contrasts (3 baselines x 4 folds = Holm-12 per domain family)
    contrast_names = [
        ("sm_static_eps1_vs_max_cosine", "sm_static_eps1", "max_cosine_novelty"),
        ("sm_static_eps1_vs_mean_knn10", "sm_static_eps1", "mean_knn10_novelty"),
        ("sm_static_eps1_vs_raw_kernel", "sm_static_eps1", "raw_kernel_novelty"),
    ]
    contrasts: Dict[str, Any] = {}
    for ci, (cname, ma, mb) in enumerate(contrast_names):
        contrasts[cname] = stratified_cluster_auroc_ci_and_paired_test(
            scores[ma], scores[mb], y, clusters, n_boot=2000, seed=3000 + ci
        )

    fold_dict = {
        "fold": fold_name,
        "n_anchors": int(Kt_tt.shape[0]),
        "n_id": n_id,
        "n_ood": n_ood,
        "dim": int(dim),
        "active_rank": int(active_rank_ref),
        "n_isolated_id": n_iso_id,
        "n_isolated_ood": n_iso_ood,
        "fp64_invariants": fp64_inv,
        "aurocs": aurocs_rounded,
        "contrasts": contrasts,
        "online_adaptation": online_diag,
    }
    return fold_dict, raw_aurocs


def run_experiment_a(
    items_5llm: List[Dict[str, Any]],
    n_tr_5llm: int,
    N_sub_5llm: int,
    wiki_all: Dict[str, Any],
    wd_all: Dict[str, Any],
    val_labels: Dict[str, str],
) -> Dict[str, Any]:
    """Run Experiment A across 5-LLM (4-fold LODO) and ChEMBL FDA Drugs (4-fold LOSO)."""
    domains_lodo = ["D2_countries", "D3_cities", "D4_languages", "D5_products"]
    folds_5llm: Dict[str, Any] = {}
    raw_a1_aurocs: Dict[str, Dict[str, float]] = {}

    for dom in domains_lodo:
        tr_idx = [i for i in range(n_tr_5llm) if items_5llm[i]["domain"] != dom]
        ho_id_idx = [i for i in range(n_tr_5llm, N_sub_5llm) if items_5llm[i]["domain"] != dom]
        ho_ood_idx = [i for i in range(n_tr_5llm, N_sub_5llm) if items_5llm[i]["domain"] == dom]
        assert len({items_5llm[i]["subject"] for i in tr_idx} & {items_5llm[i]["subject"] for i in ho_id_idx + ho_ood_idx}) == 0

        order = tr_idx + ho_id_idx + ho_ood_idx
        n_anc = len(tr_idx)
        feats_wk, feats_wd = tokenize_5llm_subset_fail_closed(
            items_5llm, order, tr_idx, wiki_all, wd_all, val_labels
        )
        Kwk_tt, Kwk_at, Kwk_raw_at, _ = build_train_only_blocks_sym_loo_deterministic(feats_wk, n_anc, knn_k=40)
        Kwd_tt, Kwd_at, Kwd_raw_at, _ = build_train_only_blocks_sym_loo_deterministic(feats_wd, n_anc, knn_k=40)
        Kt_tt, Kt_at = bv4.fuse_blocks(Kwk_tt, Kwk_at, Kwd_tt, Kwd_at)
        Kraw_at = 0.5 * (Kwk_raw_at + Kwd_raw_at)

        y_ood = np.array([0] * len(ho_id_idx) + [1] * len(ho_ood_idx), dtype=np.int64)
        clusters = [items_5llm[i]["object"] for i in ho_id_idx + ho_ood_idx]
        fold_res, raw_a = evaluate_surprise_fold(
            dom, Kt_tt, Kt_at[n_anc:], Kraw_at[n_anc:], y_ood, clusters, dim=128, knn_k_raw=40, n_online_perms=150
        )
        folds_5llm[dom] = fold_res
        raw_a1_aurocs[dom] = raw_a
        oa = fold_res["online_adaptation"]
        print(
            f"  [A1 5-LLM {dom:12s}] rk={fold_res['active_rank']}/{fold_res['dim']} "
            f"SM_st={fold_res['aurocs']['sm_static_eps1']:.4f} "
            f"SM_on={oa['auroc_mean']:.4f} "
            f"1NN={fold_res['aurocs']['max_cosine_novelty']:.4f} "
            f"k10={fold_res['aurocs']['mean_knn10_novelty']:.4f} "
            f"rawK={fold_res['aurocs']['raw_kernel_novelty']:.4f} "
            f"rawDeg={fold_res['aurocs']['raw_knn_degree_novelty']:.4f} "
            f"preRad={fold_res['aurocs']['prenorm_resolvent_radius_novelty']:.4f} | "
            f"DiD_pm={oa['did_pos_matched_mean']:+.4f}±{oa['did_pos_matched_se']:.4f}",
            flush=True,
        )

    # Holm-12 across 4 folds x 3 static baseline contrasts
    a1_keys, a1_pvals = [], []
    for dom in domains_lodo:
        for cname, cdict in folds_5llm[dom]["contrasts"].items():
            a1_keys.append((dom, cname))
            a1_pvals.append(cdict["p_two_sided"])
    for (dom, cname), ph in zip(a1_keys, holm_adjust(a1_pvals)):
        folds_5llm[dom]["contrasts"][cname]["p_holm_12"] = round(float(ph), 6)

    methods_a = list(raw_a1_aurocs[domains_lodo[0]].keys())
    macro_5llm = {
        m: round(float(np.mean([raw_a1_aurocs[d][m] for d in domains_lodo])), 4)
        for m in methods_a
    }

    # --- A2: Real 2D ChEMBL FDA Drugs (4-fold Leave-One-Superclass-Out) ---
    mol_ds = json.load(open(E7_ROOT / "cache/e7c_molecules_dataset.json"))
    mitems = mol_ds["items"]
    phys_all = [be7.compute_rdkit_physics(it["smiles"]) for it in mitems]
    assert all(p is not None for p in phys_all)

    superclasses_loso = ["CNS", "anti_infective", "immune_inflam", "cardio_renal_hema"]
    folds_mol: Dict[str, Any] = {}
    raw_a2_aurocs: Dict[str, Dict[str, float]] = {}

    for sup in superclasses_loso:
        tr_idx = [i for i, it in enumerate(mitems) if it["split"] == "train" and it["superclass"] != sup]
        ho_id_idx = [i for i, it in enumerate(mitems) if it["split"] != "train" and it["superclass"] != sup]
        ho_ood_idx = [i for i, it in enumerate(mitems) if it["split"] != "train" and it["superclass"] == sup]
        assert len({mitems[i]["ik14"] for i in tr_idx} & {mitems[i]["ik14"] for i in ho_id_idx + ho_ood_idx}) == 0

        order = tr_idx + ho_id_idx + ho_ood_idx
        n_anc = len(tr_idx)
        phys_ord = [phys_all[i] for i in order]
        N_cur = len(phys_ord)
        fps4 = [m["fp4"] for m in phys_ord]
        fps6 = [m["fp6"] for m in phys_ord]
        maccs = [m["maccs"] for m in phys_ord]
        D_mat = np.stack([m["desc"] for m in phys_ord], axis=0)
        mu_d = D_mat[:n_anc].mean(axis=0, keepdims=True)
        sd_d = np.maximum(D_mat[:n_anc].std(axis=0, keepdims=True), 1e-6)
        Dn = (D_mat - mu_d) / sd_d

        Kraw = np.zeros((N_cur, n_anc), dtype=np.float64)
        for i in range(N_cur):
            s4 = np.array(DataStructs.BulkTanimotoSimilarity(fps4[i], fps4[:n_anc]), dtype=np.float64)
            s6 = np.array(DataStructs.BulkTanimotoSimilarity(fps6[i], fps6[:n_anc]), dtype=np.float64)
            sm = np.array(DataStructs.BulkTanimotoSimilarity(maccs[i], maccs[:n_anc]), dtype=np.float64)
            sd = np.exp(-np.sum((Dn[:n_anc] - Dn[i][None, :]) ** 2, axis=1) / (2.0 * 15.0))
            Kraw[i] = 0.45 * s4 + 0.25 * s6 + 0.20 * sm + 0.10 * sd

        Kt_tt, Kt_at = build_sym_knn_coupling(Kraw, n_train=n_anc, knn_k=25)
        y_ood = np.array([0] * len(ho_id_idx) + [1] * len(ho_ood_idx), dtype=np.int64)
        clusters = [
            mitems[i]["gen_scaffold"] if mitems[i]["gen_scaffold"] else f"ACYCLIC:{mitems[i]['ik14']}"
            for i in ho_id_idx + ho_ood_idx
        ]
        fold_res, raw_a = evaluate_surprise_fold(
            sup, Kt_tt, Kt_at[n_anc:], Kraw[n_anc:], y_ood, clusters, dim=64, knn_k_raw=25, n_online_perms=150
        )
        folds_mol[sup] = fold_res
        raw_a2_aurocs[sup] = raw_a
        oa = fold_res["online_adaptation"]
        print(
            f"  [A2 Mol   {sup:17s}] rk={fold_res['active_rank']}/{fold_res['dim']} "
            f"SM_st={fold_res['aurocs']['sm_static_eps1']:.4f} "
            f"SM_on={oa['auroc_mean']:.4f} "
            f"1NN={fold_res['aurocs']['max_cosine_novelty']:.4f} "
            f"k10={fold_res['aurocs']['mean_knn10_novelty']:.4f} "
            f"rawK={fold_res['aurocs']['raw_kernel_novelty']:.4f} "
            f"rawDeg={fold_res['aurocs']['raw_knn_degree_novelty']:.4f} "
            f"preRad={fold_res['aurocs']['prenorm_resolvent_radius_novelty']:.4f} | "
            f"DiD_pm={oa['did_pos_matched_mean']:+.4f}±{oa['did_pos_matched_se']:.4f}",
            flush=True,
        )

    a2_keys, a2_pvals = [], []
    for sup in superclasses_loso:
        for cname, cdict in folds_mol[sup]["contrasts"].items():
            a2_keys.append((sup, cname))
            a2_pvals.append(cdict["p_two_sided"])
    for (sup, cname), ph in zip(a2_keys, holm_adjust(a2_pvals)):
        folds_mol[sup]["contrasts"][cname]["p_holm_12"] = round(float(ph), 6)

    macro_mol = {
        m: round(float(np.mean([raw_a2_aurocs[s][m] for s in superclasses_loso])), 4)
        for m in methods_a
    }

    return {
        "a1_5llm_lodo": {
            "folds": folds_5llm,
            "macro_auroc": macro_5llm,
        },
        "a2_chembl_drugs_loso": {
            "n_total_drugs": len(mitems),
            "folds": folds_mol,
            "macro_auroc": macro_mol,
        },
    }


def run_ratio_probing_diagnostic(
    Z_tr: np.ndarray,
    Z_ho: np.ndarray,
    items: List[Dict[str, Any]],
    n_tr: int,
    N_sub: int,
) -> Dict[str, Any]:
    """Verify scale-invariant `ratio_margin_score` on ALL 628 seen-domain held-out 5-LLM items."""
    doms_tr = [items[i]["domain"] for i in range(n_tr)]
    doms_ho = [items[i]["domain"] for i in range(n_tr, N_sub)]
    seen_doms = sorted(set(doms_tr))
    centroids = np.stack(
        [row_l2_normalize(Z_tr[[i for i, d in enumerate(doms_tr) if d == dom]].mean(axis=0, keepdims=True))[0] for dom in seen_doms],
        axis=0,
    )
    ratios = np.empty(len(Z_ho), dtype=np.float64)
    correct = np.empty(len(Z_ho), dtype=bool)
    max_scale_err = 0.0
    in_seen = np.array([d in seen_doms for d in doms_ho], dtype=bool)
    for i in range(len(Z_ho)):
        r1 = ratio_margin_score(Z_ho[i], centroids, metric="cosine")
        if in_seen[i]:
            r_scaled = ratio_margin_score(7.3 * Z_ho[i], 0.19 * centroids, metric="cosine")
            max_scale_err = max(max_scale_err, abs(r1.ratio - r_scaled.ratio))
        ratios[i] = r1.ratio
        correct[i] = (seen_doms[r1.top1_index] == doms_ho[i])

    acc = float(np.mean(correct[in_seen]))
    auroc_correct = compute_auroc(ratios[in_seen], correct[in_seen])
    return {
        "n_seen_domains": len(seen_doms),
        "n_eval_items": int(np.sum(in_seen)),
        "nearest_centroid_domain_acc": round(acc, 4),
        "ratio_margin_correctness_auroc": round(auroc_correct, 4),
        "max_positive_scale_invariance_err_all_eval": float(f"{max_scale_err:.3e}"),
    }


# --------------------------------------------------------------------------- #
# Experiment B — Zero-NN Active Anchor Selection for 5-LLM Procrustes Alignment
# --------------------------------------------------------------------------- #

def select_sm_from_start(Z: np.ndarray, k: int, eps0: float, start_idx: int) -> np.ndarray:
    """Greedy Sherman-Morrison max-surprise selection initialized at `start_idx`."""
    if k <= 1:
        return np.array([int(start_idx)], dtype=np.int64)[:k]
    mask = np.ones(len(Z), dtype=bool)
    mask[int(start_idx)] = False
    rest = np.flatnonzero(mask)
    res = select_max_surprise_subset(Z[rest], k=k - 1, eps0=eps0, Z_initial=Z[int(start_idx) : int(start_idx) + 1])
    return np.concatenate([np.array([int(start_idx)], dtype=np.int64), rest[res.indices]])


def select_fps_from_start(Z: np.ndarray, k: int, start_idx: int) -> np.ndarray:
    """Deterministic greedy farthest-point (k-center) cosine sampling on S^{D-1}."""
    Zn = row_l2_normalize(Z)
    sel = [int(start_idx)]
    max_sim = Zn @ Zn[int(start_idx)]
    avail = np.ones(len(Zn), dtype=bool)
    avail[int(start_idx)] = False
    for _ in range(1, k):
        scores = np.where(avail, max_sim, np.inf)
        min_val = float(np.min(scores))
        tol = 1e-12 * max(1.0, abs(min_val))
        nxt = int(np.flatnonzero(avail & (max_sim <= min_val + tol))[0])
        sel.append(nxt)
        avail[nxt] = False
        max_sim = np.maximum(max_sim, Zn @ Zn[nxt])
    return np.array(sel, dtype=np.int64)


def select_kmeanspp_from_start(Z: np.ndarray, k: int, start_idx: int, seed: int) -> np.ndarray:
    """Pure-geometry k-means++ (D^2) diversity sampling on S^{D-1} initialized at `start_idx`."""
    Zn = row_l2_normalize(Z)
    rng = np.random.default_rng(int(seed))
    sel = [int(start_idx)]
    min_d2 = np.maximum(2.0 - 2.0 * (Zn @ Zn[int(start_idx)]), 0.0)
    avail = np.ones(len(Zn), dtype=bool)
    avail[int(start_idx)] = False
    for _ in range(1, k):
        w = np.where(avail, min_d2, 0.0)
        tot = float(np.sum(w))
        if tot <= 1e-15:
            rem = np.flatnonzero(avail)
            nxt = int(rng.choice(rem))
        else:
            p = w / tot
            nxt = int(rng.choice(len(Zn), p=p))
        sel.append(nxt)
        avail[nxt] = False
        d2_new = np.maximum(2.0 - 2.0 * (Zn @ Zn[nxt]), 0.0)
        min_d2 = np.minimum(min_d2, d2_new)
    return np.array(sel, dtype=np.int64)


def select_leverage_sampling(lev_scores: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Standard randomized statistical leverage-score sampling without replacement (P1-3)."""
    w = np.maximum(np.asarray(lev_scores, dtype=np.float64), 0.0)
    p = w / float(np.sum(w))
    rng = np.random.default_rng(int(seed))
    return np.asarray(rng.choice(len(w), size=int(k), replace=False, p=p), dtype=np.int64)


def eval_procrustes_subset_unpaired_pca(
    anc: np.ndarray,
    Zp_tr: np.ndarray,
    Zp_ho: np.ndarray,
    H_pca_list: List[Tuple[str, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Protocol B1: Unpaired PCA basis (d_proj=64) + rigid orthogonal Procrustes on `anc` ONLY."""
    n_ho = len(Zp_ho)
    n_llms = len(H_pca_list)
    hits10 = np.zeros((n_llms, n_ho), dtype=np.float64)
    per_llm: Dict[str, Dict[str, float]] = {}
    t1_l, t10_l, mrr_l = [], [], []
    for mi, (mname, Hp_tr, Hp_ho) in enumerate(H_pca_list):
        R, _ = orthogonal_procrustes(Zp_tr[anc], Hp_tr[anc])
        C = row_l2_normalize(Zp_ho @ R) @ Hp_ho.T
        diag = np.diag(C)
        ranks = np.sum(C > diag[:, None], axis=1) + 1
        hits10[mi] = (ranks <= 10).astype(np.float64)
        t1 = float(np.mean(ranks == 1))
        t10 = float(np.mean(ranks <= 10))
        mrr = float(np.mean(1.0 / ranks))
        t1_l.append(t1)
        t10_l.append(t10)
        mrr_l.append(mrr)
        per_llm[mname] = {"top1": round(t1, 4), "top10": round(t10, 4), "mrr": round(mrr, 4)}
    return hits10.mean(axis=0), {
        "top1": float(np.mean(t1_l)),
        "top10": float(np.mean(t10_l)),
        "mrr": float(np.mean(mrr_l)),
        "per_llm": per_llm,
    }


def eval_procrustes_subset_pure_labeled(
    eng: LivingPlatonicManifold,
    anc: np.ndarray,
    Z_ho: np.ndarray,
    H_list: List[Tuple[str, np.ndarray]],
    n_tr: int,
    d_proj: int = 64,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Protocol B2: Pure labeled-only `LivingPlatonicManifold.attach_compass` (ZERO unlabeled H_tr)."""
    n_ho = len(Z_ho)
    n_llms = len(H_list)
    hits10 = np.zeros((n_llms, n_ho), dtype=np.float64)
    per_llm: Dict[str, Dict[str, float]] = {}
    t1_l, t10_l, mrr_l = [], [], []
    d_eff_used = 0
    for mi, (mname, H) in enumerate(H_list):
        ch = eng.attach_compass(H[:n_tr][anc], d_proj=d_proj, anchor_idx=anc)
        d_eff_used = int(ch.R.shape[0])
        Zp = eng.project_to_compass(Z_ho)
        Hp = eng.project_target_to_compass(H[n_tr:])
        C = Zp @ Hp.T
        diag = np.diag(C)
        ranks = np.sum(C > diag[:, None], axis=1) + 1
        hits10[mi] = (ranks <= 10).astype(np.float64)
        t1 = float(np.mean(ranks == 1))
        t10 = float(np.mean(ranks <= 10))
        mrr = float(np.mean(1.0 / ranks))
        t1_l.append(t1)
        t10_l.append(t10)
        mrr_l.append(mrr)
        per_llm[mname] = {"top1": round(t1, 4), "top10": round(t10, 4), "mrr": round(mrr, 4)}
    return hits10.mean(axis=0), {
        "top1": float(np.mean(t1_l)),
        "top10": float(np.mean(t10_l)),
        "mrr": float(np.mean(mrr_l)),
        "d_eff": d_eff_used,
        "per_llm": per_llm,
    }


def subset_geometry_diagnostics(
    anc: np.ndarray,
    Zp_tr: np.ndarray,
    items: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Compute log-det volume in Zp64, unique domain count, and unique object count."""
    d = Zp_tr.shape[1]
    _, ld = np.linalg.slogdet(np.eye(d) + Zp_tr[anc].T @ Zp_tr[anc])
    return {
        "logdet_zp64_eps1": float(ld),
        "unique_domains": float(len({items[i]["domain"] for i in anc})),
        "unique_objects": float(len({items[i]["object"] for i in anc})),
    }


def run_experiment_b(
    eng: LivingPlatonicManifold,
    Kt_tt: np.ndarray,
    Z_tr: np.ndarray,
    Z_ho: np.ndarray,
    H_list: List[Tuple[str, np.ndarray]],
    items: List[Dict[str, Any]],
    n_tr: int,
    N_sub: int,
) -> Dict[str, Any]:
    """Run Experiment B across budgets N in {16, 32, 64, 128, 256} and 10 paired seeds."""
    d_proj = 64
    budgets = [16, 32, 64, 128, 256]
    seeds = list(range(20260, 20270))  # 10 seeds
    ho_objs = [items[i]["object"] for i in range(n_tr, N_sub)]

    # Pure-physics top-64 PCA chart of Z_tr (ZERO LLM labels!)
    z_mu = Z_tr.mean(axis=0, keepdims=True)
    Uz, _, Vt_z = np.linalg.svd(Z_tr - z_mu, full_matrices=False)
    Pz = Vt_z[:d_proj].T
    Zp_tr = row_l2_normalize((Z_tr - z_mu) @ Pz)
    Zp_ho = row_l2_normalize((Z_ho - z_mu) @ Pz)

    # Exact chart-matched statistical leverage scores in Zp64: ||U_z[:, :64]||_2^2 (P1-3)
    lev_zp64 = np.sum(Uz[:, :d_proj] ** 2, axis=1)

    # Unpaired PCA charts of H_tr (zero correspondence!) for Protocol B1
    H_pca_list: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for mname, H in H_list:
        h_mu = H[:n_tr].mean(axis=0, keepdims=True)
        _, _, Vt_h = np.linalg.svd(H[:n_tr] - h_mu, full_matrices=False)
        Ph = Vt_h[:d_proj].T
        Hp_tr = row_l2_normalize((H[:n_tr] - h_mu) @ Ph)
        Hp_ho = row_l2_normalize((H[n_tr:] - h_mu) @ Ph)
        H_pca_list.append((mname, Hp_tr, Hp_ho))

    all_idx = np.arange(n_tr, dtype=np.int64)
    _, ref_b1 = eval_procrustes_subset_unpaired_pca(all_idx, Zp_tr, Zp_ho, H_pca_list)
    _, ref_b2 = eval_procrustes_subset_pure_labeled(eng, all_idx, Z_ho, H_list, n_tr, d_proj=d_proj)

    # Secondary known-weak deterministic top-k leverage scores on Kt_tt (retained for transparency)
    evals, evecs = eigh(0.5 * (Kt_tt + Kt_tt.T))
    U64_k = evecs[:, -(d_proj + 1) : -1] if evals[-1] > 0.999 else evecs[:, -d_proj:]
    lev_spec64 = np.sum(U64_k ** 2, axis=1)
    lam_pos = np.maximum(evals, 0.0)
    lev_kridge = np.sum((evecs ** 2) * (lam_pos / (lam_pos + 0.5))[None, :], axis=1)

    methods_all = [
        "random_uniform",
        "leverage_sampling_zp64",
        "kmeanspp_zp64",
        "max_surprise_sm_eps01",
        "max_surprise_sm_eps1",
        "max_surprise_sm_eps10",
        "farthest_point_cosine",
        "leverage_zp64_topk_det",
        "leverage_spectral_topk_det",
        "leverage_ridge_topk_det",
        "ablation_sm_eps1_Z256",
        "ablation_fps_Z256",
    ]

    results_b1: Dict[str, Any] = {}
    results_b2: Dict[str, Any] = {}
    budget_meta: Dict[str, Any] = {}
    det_idx0_b1: Dict[str, Any] = {}
    det_idx0_b2: Dict[str, Any] = {}
    hits_b1_store: Dict[int, Dict[str, np.ndarray]] = {}
    hits_b2_store: Dict[int, Dict[str, np.ndarray]] = {}

    for N in budgets:
        hits_b1_store[N] = {}
        hits_b2_store[N] = {}
        b1_budget: Dict[str, Any] = {}
        b2_budget: Dict[str, Any] = {}

        rand_draws = [np.random.default_rng(s).choice(n_tr, size=N, replace=False) for s in seeds]
        start_indices = [int(d[0]) for d in rand_draws]

        det_subsets = {
            "leverage_zp64_topk_det": np.argsort(-lev_zp64, kind="mergesort")[:N],
            "leverage_spectral_topk_det": np.argsort(-lev_spec64, kind="mergesort")[:N],
            "leverage_ridge_topk_det": np.argsort(-lev_kridge, kind="mergesort")[:N],
        }
        idx0_subsets = {
            "sm_eps1_idx0": select_max_surprise_subset(Zp_tr, k=N, eps0=1.0).indices,
            "sm_eps10_idx0": select_max_surprise_subset(Zp_tr, k=N, eps0=10.0).indices,
            "fps_idx0": select_fps_from_start(Zp_tr, N, 0),
        }
        det_idx0_b1[str(N)] = {}
        det_idx0_b2[str(N)] = {}
        for k_i0, sub_i0 in idx0_subsets.items():
            _, m1 = eval_procrustes_subset_unpaired_pca(sub_i0, Zp_tr, Zp_ho, H_pca_list)
            _, m2 = eval_procrustes_subset_pure_labeled(eng, sub_i0, Z_ho, H_list, n_tr, d_proj=d_proj)
            det_idx0_b1[str(N)][k_i0] = {kk: round(m1[kk], 4) for kk in ("top1", "top10", "mrr")}
            det_idx0_b2[str(N)][k_i0] = {kk: round(m2[kk], 4) for kk in ("top1", "top10", "mrr")}

        d_eff_b2_cur = min(d_proj, N - 1)
        for m in methods_all:
            if m in det_subsets:
                subs = [det_subsets[m]]
            elif m == "random_uniform":
                subs = rand_draws
            elif m == "leverage_sampling_zp64":
                subs = [select_leverage_sampling(lev_zp64, N, s + 50000) for s in seeds]
            elif m == "kmeanspp_zp64":
                subs = [select_kmeanspp_from_start(Zp_tr, N, st, s + 60000) for st, s in zip(start_indices, seeds)]
            elif m == "max_surprise_sm_eps01":
                subs = [select_sm_from_start(Zp_tr, N, 0.1, st) for st in start_indices]
            elif m == "max_surprise_sm_eps1":
                subs = [select_sm_from_start(Zp_tr, N, 1.0, st) for st in start_indices]
            elif m == "max_surprise_sm_eps10":
                subs = [select_sm_from_start(Zp_tr, N, 10.0, st) for st in start_indices]
            elif m == "farthest_point_cosine":
                subs = [select_fps_from_start(Zp_tr, N, st) for st in start_indices]
            elif m == "ablation_sm_eps1_Z256":
                subs = [select_sm_from_start(Z_tr, N, 1.0, st) for st in start_indices]
            elif m == "ablation_fps_Z256":
                subs = [select_fps_from_start(Z_tr, N, st) for st in start_indices]
            else:
                raise ValueError(m)

            h1_list, h2_list = [], []
            m1_t1, m1_t10, m1_mrr = [], [], []
            m2_t1, m2_t10, m2_mrr = [], [], []
            per_llm_b1_acc: Dict[str, List[float]] = defaultdict(list)
            geom_ld, geom_dom, geom_obj = [], [], []

            for sub in subs:
                h1, r1 = eval_procrustes_subset_unpaired_pca(sub, Zp_tr, Zp_ho, H_pca_list)
                h2, r2 = eval_procrustes_subset_pure_labeled(eng, sub, Z_ho, H_list, n_tr, d_proj=d_proj)
                d_eff_b2_cur = r2["d_eff"]
                h1_list.append(h1)
                h2_list.append(h2)
                m1_t1.append(r1["top1"]); m1_t10.append(r1["top10"]); m1_mrr.append(r1["mrr"])
                m2_t1.append(r2["top1"]); m2_t10.append(r2["top10"]); m2_mrr.append(r2["mrr"])
                for mname, dvals in r1["per_llm"].items():
                    per_llm_b1_acc[mname].append(dvals["top10"])
                gd = subset_geometry_diagnostics(sub, Zp_tr, items)
                geom_ld.append(gd["logdet_zp64_eps1"])
                geom_dom.append(gd["unique_domains"])
                geom_obj.append(gd["unique_objects"])

            hits_b1_store[N][m] = np.mean(np.stack(h1_list, axis=0), axis=0)
            hits_b2_store[N][m] = np.mean(np.stack(h2_list, axis=0), axis=0)

            def _agg(vals: List[float]) -> Tuple[float, float]:
                mean_v = float(np.mean(vals))
                sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                return round(mean_v, 4), round(sd_v, 4)

            t1_m, t1_sd = _agg(m1_t1); t10_m, t10_sd = _agg(m1_t10); mrr_m, mrr_sd = _agg(m1_mrr)
            b1_budget[m] = {
                "n_draws": len(subs),
                "top1_mean": t1_m, "top1_sd": t1_sd,
                "top10_mean": t10_m, "top10_sd": t10_sd,
                "mrr_mean": mrr_m, "mrr_sd": mrr_sd,
                "per_seed_top10": [round(x, 4) for x in m1_t10],
                "per_llm_top10_mean": {k: round(float(np.mean(v)), 4) for k, v in per_llm_b1_acc.items()},
                "logdet_zp64_eps1_mean": round(float(np.mean(geom_ld)), 2),
                "unique_domains_mean": round(float(np.mean(geom_dom)), 2),
                "unique_objects_mean": round(float(np.mean(geom_obj)), 2),
            }

            t1_m2, t1_sd2 = _agg(m2_t1); t10_m2, t10_sd2 = _agg(m2_t10); mrr_m2, mrr_sd2 = _agg(m2_mrr)
            b2_budget[m] = {
                "n_draws": len(subs),
                "top1_mean": t1_m2, "top1_sd": t1_sd2,
                "top10_mean": t10_m2, "top10_sd": t10_sd2,
                "mrr_mean": mrr_m2, "mrr_sd": mrr_sd2,
                "per_seed_top10": [round(x, 4) for x in m2_t10],
            }

        # P2-4: Exact Spearman rank correlation between subset log-det and B1 Top-10 across all 12 methods
        lds_all = [b1_budget[m]["logdet_zp64_eps1_mean"] for m in methods_all]
        t10s_all = [b1_budget[m]["top10_mean"] for m in methods_all]
        rho_ld, p_ld = spearmanr(lds_all, t10s_all)

        budget_meta[str(N)] = {
            "b1_d_proj": d_proj,
            "b1_underdetermined_procrustes": bool(N < d_proj),
            "b2_d_eff": int(d_eff_b2_cur),
            "b1_logdet_top10_spearman_rho": round(float(rho_ld), 4),
            "b1_logdet_top10_spearman_p": round(float(p_ld), 6),
        }
        results_b1[str(N)] = b1_budget
        results_b2[str(N)] = b2_budget

        print(
            f"  [B1 UnpairedPCA N={N:3d}] rand={b1_budget['random_uniform']['top10_mean']*100:5.2f}% "
            f"LevSamp={b1_budget['leverage_sampling_zp64']['top10_mean']*100:5.2f}% "
            f"KM++={b1_budget['kmeanspp_zp64']['top10_mean']*100:5.2f}% | "
            f"SM(1.0)={b1_budget['max_surprise_sm_eps1']['top10_mean']*100:5.2f}% "
            f"FPS={b1_budget['farthest_point_cosine']['top10_mean']*100:5.2f}% | "
            f"TopK_LevZp={b1_budget['leverage_zp64_topk_det']['top10_mean']*100:5.2f}% "
            f"rho(ld,T10)={rho_ld:.3f}",
            flush=True,
        )
        print(
            f"  [B2 PureLabeled N={N:3d} d_eff={d_eff_b2_cur:2d}] rand={b2_budget['random_uniform']['top10_mean']*100:5.2f}% "
            f"LevSamp={b2_budget['leverage_sampling_zp64']['top10_mean']*100:5.2f}% "
            f"KM++={b2_budget['kmeanspp_zp64']['top10_mean']*100:5.2f}% | "
            f"SM(1.0)={b2_budget['max_surprise_sm_eps1']['top10_mean']*100:5.2f}% "
            f"FPS={b2_budget['farthest_point_cosine']['top10_mean']*100:5.2f}%",
            flush=True,
        )

    # Primary fair 10-seed contrasts (4 baselines x 5 budgets = unified Holm-20 per protocol!)
    primary_contrast_specs = [
        ("sm_eps1_vs_random", "max_surprise_sm_eps1", "random_uniform"),
        ("sm_eps1_vs_lev_sampling_zp64", "max_surprise_sm_eps1", "leverage_sampling_zp64"),
        ("sm_eps1_vs_kmeanspp_zp64", "max_surprise_sm_eps1", "kmeanspp_zp64"),
        ("sm_eps1_vs_fps", "max_surprise_sm_eps1", "farthest_point_cosine"),
    ]
    tests_b1_primary: Dict[str, Any] = {}
    tests_b2_primary: Dict[str, Any] = {}
    b1_order, b1_p = [], []
    b2_order, b2_p = [], []

    for bi, N in enumerate(budgets):
        for ci, (cname, ma, mb) in enumerate(primary_contrast_specs):
            key = f"N{N}_{cname}"
            t1 = cluster_signflip_two_sided(
                hits_b1_store[N][ma], hits_b1_store[N][mb], ho_objs, n_perm=10000, seed=5000 + bi * 10 + ci
            )
            t2 = cluster_signflip_two_sided(
                hits_b2_store[N][ma], hits_b2_store[N][mb], ho_objs, n_perm=10000, seed=6000 + bi * 10 + ci
            )
            tests_b1_primary[key] = t1
            tests_b2_primary[key] = t2
            b1_order.append(key); b1_p.append(t1["p_two_sided"])
            b2_order.append(key); b2_p.append(t2["p_two_sided"])

    for k, ph in zip(b1_order, holm_adjust(b1_p)):
        tests_b1_primary[k]["p_holm_20"] = round(float(ph), 6)
    for k, ph in zip(b2_order, holm_adjust(b2_p)):
        tests_b2_primary[k]["p_holm_20"] = round(float(ph), 6)

    # Secondary known-weak deterministic top-k leverage contrasts (Holm-15 per protocol)
    sec_contrast_specs = [
        ("sm_eps1_vs_lev_zp64_topk_det", "max_surprise_sm_eps1", "leverage_zp64_topk_det"),
        ("sm_eps1_vs_lev_spec_topk_det", "max_surprise_sm_eps1", "leverage_spectral_topk_det"),
        ("sm_eps1_vs_lev_ridge_topk_det", "max_surprise_sm_eps1", "leverage_ridge_topk_det"),
    ]
    tests_b1_sec: Dict[str, Any] = {}
    tests_b2_sec: Dict[str, Any] = {}
    s1_order, s1_p, s2_order, s2_p = [], [], [], []
    for bi, N in enumerate(budgets):
        for ci, (cname, ma, mb) in enumerate(sec_contrast_specs):
            key = f"N{N}_{cname}"
            t1 = cluster_signflip_two_sided(
                hits_b1_store[N][ma], hits_b1_store[N][mb], ho_objs, n_perm=10000, seed=7000 + bi * 10 + ci
            )
            t2 = cluster_signflip_two_sided(
                hits_b2_store[N][ma], hits_b2_store[N][mb], ho_objs, n_perm=10000, seed=8000 + bi * 10 + ci
            )
            tests_b1_sec[key] = t1; tests_b2_sec[key] = t2
            s1_order.append(key); s1_p.append(t1["p_two_sided"])
            s2_order.append(key); s2_p.append(t2["p_two_sided"])
    for k, ph in zip(s1_order, holm_adjust(s1_p)):
        tests_b1_sec[k]["p_holm_15"] = round(float(ph), 6)
    for k, ph in zip(s2_order, holm_adjust(s2_p)):
        tests_b2_sec[k]["p_holm_15"] = round(float(ph), 6)

    return {
        "n_train_pool": n_tr,
        "n_heldout": N_sub - n_tr,
        "n_object_clusters_ho": len(set(ho_objs)),
        "d_proj": d_proj,
        "budgets": budgets,
        "budget_metadata": budget_meta,
        "seeds": seeds,
        "full_900_reference": {
            "protocol_b1_unpaired_pca64": {k: round(ref_b1[k], 4) for k in ("top1", "top10", "mrr")},
            "protocol_b2_pure_labeled_compass64": {k: round(ref_b2[k], 4) for k in ("top1", "top10", "mrr")},
        },
        "protocol_b1_unpaired_pca64": results_b1,
        "protocol_b2_pure_labeled_compass64": results_b2,
        "deterministic_index0_check": {
            "protocol_b1": det_idx0_b1,
            "protocol_b2": det_idx0_b2,
        },
        "object_cluster_tests_b1_primary_holm20": tests_b1_primary,
        "object_cluster_tests_b2_primary_holm20": tests_b2_primary,
        "object_cluster_tests_b1_secondary_topk_holm15": tests_b1_sec,
        "object_cluster_tests_b2_secondary_topk_holm15": tests_b2_sec,
    }


def main() -> None:
    t0 = time.perf_counter()
    cache = E6_ROOT / "cache"
    ds = json.load(open(cache / "v4_unified_dataset.json"))
    n_tr, n_va, n_leg = ds["n_train"], ds["n_val"], ds["n_legacy_test"]
    N_sub = n_tr + n_va + n_leg
    items = ds["items"][:N_sub]

    wiki_all = dict(json.load(open(cache / "wikipedia_raw.json")))
    wd_all = dict(json.load(open(cache / "wikidata_raw.json")))
    val_labels = dict(json.load(open(cache / "wikidata_value_labels.json")))

    # Hash-seed-deterministic full train/held-out 5-LLM coupling blocks (P1-1)
    feats_wk_full, feats_wd_full = tokenize_5llm_subset_fail_closed(
        items, list(range(N_sub)), list(range(n_tr)), wiki_all, wd_all, val_labels
    )
    Kwk_tt, Kwk_at, _, _ = build_train_only_blocks_sym_loo_deterministic(feats_wk_full, n_tr, knn_k=40)
    Kwd_tt, Kwd_at, _, _ = build_train_only_blocks_sym_loo_deterministic(feats_wd_full, n_tr, knn_k=40)
    Kt_tt, Kt_at = bv4.fuse_blocks(Kwk_tt, Kwk_at, Kwd_tt, Kwd_at)

    act = np.load(cache / "e6_canonical_activations.npz")
    eid_to_pos = {e: p for p, e in enumerate(act["eval_ids"].tolist())}
    leg_pos = [eid_to_pos[items[i]["legacy_id"]] for i in range(N_sub)]
    H_list = [
        (m, act[hk][leg_pos].astype(np.float64))
        for m, hk in [
            ("llama3_8b", "H_llama3_8b_L7"),
            ("qwen25_7b", "H_qwen25_7b_L8"),
            ("gemma2_9b", "H_gemma2_9b_L12"),
            ("mistral_7b", "H_mistral_7b_L9"),
            ("falcon3_7b", "H_falcon3_7b_L6"),
        ]
    ]

    print("=== GATE 0: LivingPlatonicManifold Drift, Precision Invariants & Throughput ===", flush=True)
    gate_res = run_engine_invariants_and_throughput(Kt_tt, Kt_at[n_tr:], dim=256)
    print(
        f"  Drift PASS (0.0 across all 3 modes) | active_rank={gate_res['active_rank']}/{gate_res['dim']} "
        f"| isolated_ho={gate_res['n_isolated_ho']} | FP64 logdet_err={gate_res['precision_invariants_fp64']['logdet_abs_error']:.2e}, "
        f"inv_err={gate_res['precision_invariants_fp64']['inverse_fro_error']:.2e} | "
        f"frozen_resolvent single={gate_res['throughput_median_of_5']['frozen_resolvent_single_ms_per_item']['median_ms_per_item']:.4f} ms/item, "
        f"batch={gate_res['throughput_median_of_5']['frozen_resolvent_batch_ms_per_item']['median_ms_per_item']:.4f} ms/item",
        flush=True,
    )

    print("\n=== EXPERIMENT A: Real-Time Novel-Domain / Novel-Class Surprise Detection ===", flush=True)
    exp_a = run_experiment_a(items, n_tr, N_sub, wiki_all, wd_all, val_labels)
    print(f"  [A1 5-LLM Macro AUROC] {exp_a['a1_5llm_lodo']['macro_auroc']}", flush=True)
    print(f"  [A2 Mol   Macro AUROC] {exp_a['a2_chembl_drugs_loso']['macro_auroc']}", flush=True)

    eng_full = LivingPlatonicManifold(dim=256, geometry="tikhonov_resolvent", eps0=1.0, delta=0.5, eta=0.05)
    eng_full.fit_anchors(Kt_tt)
    Z_tr_full = eng_full.Z_anchors.copy()
    Z_ho_full = eng_full.ingest_batch(Kt_at[n_tr:], mode="frozen_resolvent", update_surprise_state=False).embeddings
    ratio_diag = run_ratio_probing_diagnostic(Z_tr_full, Z_ho_full, items, n_tr, N_sub)
    print(f"\n=== A3 Ratio Margin Diagnostic ===\n  {ratio_diag}", flush=True)

    print("\n=== EXPERIMENT B: Zero-NN Active Anchor Selection for 5-LLM Procrustes ===", flush=True)
    exp_b = run_experiment_b(eng_full, Kt_tt, Z_tr_full, Z_ho_full, H_list, items, n_tr, N_sub)

    print("\n=== EXPERIMENT B1 Primary Fair Object-Cluster Holm-20 Tests (C=118) ===", flush=True)
    for k, v in exp_b["object_cluster_tests_b1_primary_holm20"].items():
        print(
            f"  {k:34s}: Δ={v['diff_pp']:+6.2f} pp, CI={v['ci95_pp']}, p_2s={v['p_two_sided']:.4f}, p_holm={v['p_holm_20']:.4f}",
            flush=True,
        )

    out = {
        "version": "living_manifold_surprise_5llm_2.0.0",
        "single_thread_pinned": True,
        "hash_seed_independent": True,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED", "random"),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "engine_gate_and_throughput": gate_res,
        "experiment_a_surprise": exp_a,
        "experiment_a3_ratio_probing": ratio_diag,
        "experiment_b_active_anchors": exp_b,
    }
    out_path = E7_ROOT / "results_living_manifold_surprise_5llm.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

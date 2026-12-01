#!/usr/bin/env python3
"""
Zero-Parameter Pure-Physics Coherence Capital Solver Benchmark (5 Real LLMs + Scale/N Stress + R3D Cohort B)
============================================================================================================
Single-thread pinned BLAS, PYTHONHASHSEED-invariant driver benchmarking `zero_nn.coherence_capital`:
    C_p(Z) = I_phi(Z) * PR(Z)^p,    gamma_auto(Z) = 2 p N I_phi(Z) / ||Z^T Z||_F^2

Parts:
  0. Strict Inductive Isolation CI Gate (`tr_drift == 0.0`, `other_te_drift == 0.0`) on 5-LLM & R3D Cohort B,
     plus bit-for-bit evaluator verification against `bench_pareto_burg_resolvent_directed_5llm.eval_5llms_split`.
  1. Exact 5-LLM World Graph Comparison (`n_tr=900, val=241, test=388`, `C=92` test object clusters, `D=256`,
     `D_proj=192`):
       - Primary apples-to-apples `symLOO` protocol (exact Pillar-1 readout for EVERY solver)
       - Matched `anchor_eq` readout sensitivity ablation (comparing `anchor_eq` vs `anchor_eq` fairly)
       - 5-seed stability check (`seeds = 42, 101, 202, 303, 404`) at `p = 0.5` and `p = 1.0`
       - Strict `val_241` selection across `p in {0.25, 0.5, 0.75, 1.0, 1.5}`
       - Object-cluster paired 95% CIs + two-sided sign-flip p-values + Holm-Bonferroni adjustment
  2. 10^6x Scale-Invariance (`c in {1e-3, 1.0, 1e3}`) & 4.5x Graph-Size Scaling (`N in {200, 450, 900}`)
     stress tests on the real 5-LLM world graph.
  3. Cross-Domain Zero-Retuning Generalization on R3D v3.2 Cohort B (`N=597`, `28` ChEMBL SINGLE PROTEIN
     targets, `287` scaffold clusters, strict novel-scaffold `max OOF ECFP4 < 0.40`, `20 x 5` CV on `2D_E7c`,
     two-level cluster-paired CIs + Holm adjustment).

Data attribution (Part 3): Data from the ChEMBL Database
(https://chembl.gitbook.io/chembl-interface-documentation/about).

Output: `experiments/zero_nn_e7_frontier/results_coherence_capital_lohe_5llm.json`
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from collections import Counter
import hashlib
import json
import math
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from sklearn.metrics import balanced_accuracy_score, f1_score

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

E7_ROOT = Path(__file__).resolve().parent
E6_ROOT = E7_ROOT.parent / "zero_nn_platonic_plm"
CAUSAL_ROOT = E7_ROOT.parent / "platonic_centroid_causal"
R3D_V3_ROOT = E7_ROOT.parent / "r3d_v3_kabsch_bioisostere"
R3D_V2_ROOT = E7_ROOT.parent / "r3d_v2_pharmacophore_field"
R3D_V1_ROOT = E7_ROOT.parent / "r3d_v1_molecular_resonance"
PM_ROOT = E7_ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds"

for p in (PM_ROOT, E7_ROOT, E6_ROOT, CAUSAL_ROOT, R3D_V3_ROOT, R3D_V2_ROOT, R3D_V1_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bench_pareto_burg_resolvent_directed_5llm as bp  # type: ignore
import bench_spectral_duality_v3_2 as bsd  # type: ignore
import build_e6_v4_manifolds as bv4  # type: ignore
import build_zero_nn_manifolds as bzm  # type: ignore
import run_e6_step0_forensics as s0  # type: ignore
import run_platonic_centroid_causal as study  # type: ignore
from bench_r3d_v1 import (  # type: ignore
    build_sym_loo_blocks,
    compute_2d_features_v1,
    kernel_2d_e7c_train_only,
    knn10_predict_from_sim,
)
from bench_r3d_v3 import (  # type: ignore
    make_distinct_splits_all20_checked,
    two_level_cluster_test_v3,
)
from zero_nn import (
    holm_adjust,
    insert_online_burg_lohe,
    participation_ratio,
    row_l2_normalize,
    solve_burg_logdet_lohe,
    solve_tikhonov_heat_kernel,
    solve_tikhonov_resolvent,
    water_filling_diagnostics,
)
from zero_nn.coherence_capital import (
    insert_online_coherence_capital,
    insert_online_coherence_capital_burg,
    solve_coherence_capital_burg,
    solve_coherence_capital_lohe,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_l2(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return np.where(n > 1e-12, X / np.maximum(n, 1e-12), 0.0)


def inductive_nystrom_with_anchors(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    D: int = 256,
    diffusion_t: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Pillar-1 Diffusion Nyström returning BOTH:
      - Z_sym    : symmetric-LOO readout (bit-equivalent to bv4.inductive_nystrom_sym_loo)
      - Z_anc_eq : matched anchor_eq readout (exact in-sample eigenvector anchors on [:n_tr],
                   identical Nyström out-of-sample rows on [n_tr:])
    """
    n_tr = Kt_tt.shape[0]
    d_eff = min(D, n_tr - 3)
    evals, evecs = eigh(Kt_tt, subset_by_index=[n_tr - (d_eff + 2), n_tr - 1])
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    lam = evals[1 : d_eff + 1]
    U_tr = evecs[:, 1 : d_eff + 1]
    safe_lam = np.where(lam > 0.05, lam, 0.05)
    w = np.power(np.maximum(lam, 1e-6), diffusion_t)
    Z_sym = row_l2(((Kt_at @ U_tr) / safe_lam[None, :]) * w[None, :]).astype(np.float32)
    Z_tr_anc = row_l2(U_tr * w[None, :]).astype(np.float32)
    Z_anc_eq = np.vstack([Z_tr_anc, Z_sym[n_tr:]])
    return Z_sym, Z_anc_eq


def solve_nematic_with_anchors(
    Kt_tt: np.ndarray,
    Kt_at: np.ndarray,
    dim: int = 256,
    gamma_nem: float = 10.0,
    gamma_mean: float = 0.5,
    train_steps: int = 600,
    query_steps: int = 200,
    dt: float = 0.25,
    tol: float = 1e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Exact Pillar-1 Nematic Lohe returning BOTH symLOO Z_all and anchor_eq Z_tr."""
    n_tr = Kt_tt.shape[0]
    rng = np.random.default_rng(int(seed))
    Z_tr = row_l2(rng.standard_normal((n_tr, dim)))
    tr_run, tr_max = 0, 1.0
    for st in range(train_steps):
        C = (Z_tr.T @ Z_tr) / float(n_tr)
        m = Z_tr.mean(axis=0, keepdims=True)
        G = (Kt_tt @ Z_tr) - gamma_nem * (Z_tr @ C) - gamma_mean * m
        V = G - np.sum(G * Z_tr, axis=1, keepdims=True) * Z_tr
        Zn = row_l2(Z_tr + dt * V)
        tr_max = float(np.linalg.norm(Zn - Z_tr, axis=1).max())
        Z_tr = Zn
        tr_run = st + 1
        if tr_max < tol and st >= 30:
            break
    C_tr = (Z_tr.T @ Z_tr) / float(n_tr)
    m_tr = Z_tr.mean(axis=0, keepdims=True)
    att = Kt_at @ Z_tr
    iso = np.linalg.norm(att, axis=1) < 1e-12
    Z_all = row_l2(att)
    active = ~iso
    for st in range(query_steps):
        if not np.any(active):
            break
        G = att - gamma_nem * (Z_all @ C_tr) - gamma_mean * m_tr
        V = G - np.sum(G * Z_all, axis=1, keepdims=True) * Z_all
        Zn = row_l2(Z_all + dt * V)
        rd = np.linalg.norm(Zn - Z_all, axis=1)
        Z_all = np.where(active[:, None], Zn, Z_all)
        if st >= 20:
            active = active & (rd >= tol)
    Z_all[iso] = 0.0
    return Z_all, Z_tr, {
        "train_steps": tr_run,
        "train_max_step": round(tr_max, 6),
        "train_converged": bool(tr_max < tol),
    }


def precompute_llm_target_cache(
    H_list: List[Tuple[str, np.ndarray]],
    n_tr: int,
    n_va: int,
    D_proj: int,
) -> List[Dict[str, Any]]:
    """Precompute strictly train-only target SVD and centered evaluation blocks once per LLM."""
    cache = []
    for name, H in H_list:
        B_tr = H[:n_tr].astype(np.float64)
        mu_B = B_tr.mean(axis=0)
        Bc = B_tr - mu_B[None, :]
        _, _, VtB = np.linalg.svd(Bc, full_matrices=False)
        d_eff = min(int(D_proj), n_tr - 1, B_tr.shape[1])
        V_B = VtB[:d_eff].T
        Bp = Bc @ V_B
        norm_B = float(np.linalg.norm(Bp, ord="fro"))
        r_centered_B = float(np.mean(np.linalg.norm(Bp, axis=1)))
        r_full_B = float(np.mean(np.linalg.norm(B_tr, axis=1)))
        mu_row = mu_B[None, :]
        cache.append(
            {
                "name": name,
                "mu_B": mu_B,
                "mu_row": mu_row,
                "V_B": V_B,
                "Bp": Bp,
                "norm_B": norm_B,
                "r_centered_B": r_centered_B,
                "r_full_B": r_full_B,
                "H_va_n": row_l2(H[n_tr : n_tr + n_va] - mu_row),
                "H_te_n": row_l2(H[n_tr + n_va :] - mu_row),
                "H_ho_n": row_l2(H[n_tr:] - mu_row),
            }
        )
    return cache


def eval_5llms_split_fast(
    Z_all: np.ndarray,
    n_tr: int,
    n_va: int,
    llm_cache: List[Dict[str, Any]],
    D_proj: int = 192,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Exact bit-equivalent acceleration of `bp.eval_5llms_split` using cached target SVDs."""
    Z_tr = row_l2(Z_all[:n_tr].astype(np.float64))
    Z_va = row_l2(Z_all[n_tr : n_tr + n_va].astype(np.float64))
    Z_te = row_l2(Z_all[n_tr + n_va :].astype(np.float64))
    Z_ho = row_l2(Z_all[n_tr:].astype(np.float64))

    S = Z_tr @ Z_tr.T
    D2 = np.maximum(2.0 - 2.0 * S, 0.0)
    unif = float(np.log(np.mean(np.exp(-2.0 * D2[~np.eye(n_tr, dtype=bool)]))))
    mu_A = Z_tr.mean(axis=0)
    Ac = Z_tr - mu_A[None, :]
    sv = np.linalg.svd(Ac, compute_uv=False)
    p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
    pr = float(1.0 / np.sum(p ** 2))

    _, _, VtA = np.linalg.svd(Ac, full_matrices=False)
    d_eff = min(int(D_proj), n_tr - 1, Z_tr.shape[1])
    V_A = VtA[:d_eff].T
    Ap = Ac @ V_A

    n_llm = len(llm_cache)
    subsets = {
        "val_241": (Z_va, "H_va_n"),
        "test_388": (Z_te, "H_te_n"),
        "combined_629": (Z_ho, "H_ho_n"),
    }
    res_sub: Dict[str, Dict[str, Any]] = {}
    te_t1_mat = np.zeros((n_llm, len(Z_te)), dtype=np.float64)
    te_t10_mat = np.zeros((n_llm, len(Z_te)), dtype=np.float64)

    sub_acc: Dict[str, Dict[str, List[float]]] = {
        k: {"cos": [], "top1": [], "top10": [], "mrr": []} for k in subsets
    }

    for mi, lc in enumerate(llm_cache):
        V_B = lc["V_B"][:, :d_eff]
        Bp = lc["Bp"][:, :d_eff]
        Qa, Qb, R_core, r = study._thin_partial_isometry(Ap, Bp, sv_rtol=1e-8)
        R = (Qb @ R_core) @ Qa.T
        mapped_tr = Ap @ R.T
        norm_mapped = float(np.linalg.norm(mapped_tr, ord="fro"))
        norm_B = float(np.linalg.norm(Bp, ord="fro")) if d_eff != lc["Bp"].shape[1] else lc["norm_B"]
        scale = norm_B / max(norm_mapped, study.EPS)
        r_centered_B = (
            float(np.mean(np.linalg.norm(Bp, axis=1)))
            if d_eff != lc["Bp"].shape[1]
            else lc["r_centered_B"]
        )
        mp = study.LinearRotationMap(
            mu_A=mu_A,
            mu_B=lc["mu_B"],
            V_A=V_A,
            V_B=V_B,
            R=R,
            effective_rank=r,
            scale=scale,
            r_centered_B=r_centered_B,
            r_full_B=lc["r_full_B"],
        )
        mu_row = lc["mu_row"]
        for sk, (Z_s, hkey) in subsets.items():
            Hp = mp.transform(Z_s, mode="global_s")
            C = row_l2(Hp - mu_row) @ lc[hkey].T
            diag = np.diag(C)
            ranks = np.sum(C > diag[:, None], axis=1) + 1
            sub_acc[sk]["cos"].append(float(diag.mean()))
            t1_vec = (ranks == 1).astype(np.float64)
            t10_vec = (ranks <= 10).astype(np.float64)
            sub_acc[sk]["top1"].append(float(t1_vec.mean()))
            sub_acc[sk]["top10"].append(float(t10_vec.mean()))
            sub_acc[sk]["mrr"].append(float(np.mean(1.0 / ranks)))
            if sk == "test_388":
                te_t1_mat[mi] = t1_vec
                te_t10_mat[mi] = t10_vec

    for sk in subsets:
        res_sub[sk] = {
            "cos": round(float(np.mean(sub_acc[sk]["cos"])), 4),
            "top1": round(float(np.mean(sub_acc[sk]["top1"])), 4),
            "top10": round(float(np.mean(sub_acc[sk]["top10"])), 4),
            "mrr": round(float(np.mean(sub_acc[sk]["mrr"])), 4),
        }

    return (
        {
            "PR_train": round(pr, 2),
            "uniformity_t2": round(unif, 4),
            "val_241": res_sub["val_241"],
            "test_388": res_sub["test_388"],
            "combined_629": res_sub["combined_629"],
        },
        te_t1_mat.mean(axis=0),
        te_t10_mat.mean(axis=0),
    )


def eval_5llms_test_only_fast(
    Z_tr_raw: np.ndarray,
    Z_te_raw: np.ndarray,
    H_list: List[Tuple[str, np.ndarray]],
    n_tr: int,
    test_slice: slice,
    D_proj: int = 128,
) -> Dict[str, float]:
    """Evaluate a prefix-size model (N_tr anchors) strictly on the fixed held-out test_388 slice."""
    Z_tr = row_l2(Z_tr_raw.astype(np.float64))
    Z_te = row_l2(Z_te_raw.astype(np.float64))
    sv = np.linalg.svd(Z_tr - Z_tr.mean(axis=0, keepdims=True), compute_uv=False)
    p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
    pr = float(1.0 / np.sum(p ** 2))

    cos_l, t1_l, t10_l, mrr_l = [], [], [], []
    for _, H in H_list:
        mp = study.fit_procrustes_map(Z_tr, H[:n_tr], D=D_proj)
        Hp = mp.transform(Z_te, mode="global_s")
        mu = H[:n_tr].mean(axis=0, keepdims=True)
        C = row_l2(Hp - mu) @ row_l2(H[test_slice] - mu).T
        diag = np.diag(C)
        ranks = np.sum(C > diag[:, None], axis=1) + 1
        cos_l.append(float(diag.mean()))
        t1_l.append(float(np.mean(ranks == 1)))
        t10_l.append(float(np.mean(ranks <= 10)))
        mrr_l.append(float(np.mean(1.0 / ranks)))
    return {
        "PR_train": round(pr, 2),
        "cos": round(float(np.mean(cos_l)), 4),
        "top1": round(float(np.mean(t1_l)), 4),
        "top10": round(float(np.mean(t10_l)), 4),
        "mrr": round(float(np.mean(mrr_l)), 4),
    }


def _compile_ban_regex_deterministic(ban_phrases: Set[str]) -> Optional[re.Pattern[str]]:
    """PYTHONHASHSEED-invariant ban regex (sorted by descending length, then lexicographically)."""
    phrases = sorted((p for p in ban_phrases if len(p) >= 3), key=lambda s: (-len(s), s))
    if not phrases:
        return None
    return re.compile(r"\b(?:" + "|".join(re.escape(p) for p in phrases) + r")\b")


def build_train_only_blocks_sym_loo_sorted(
    entity_features: List[List[str]],
    n_tr: int,
    min_df: int = 2,
    max_df_frac: float = 0.35,
    knn_k: int = 40,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Exact PYTHONHASHSEED-invariant version of `bv4.build_train_only_blocks_sym_loo`:
    sorts the kept vocabulary and per-row TF keys so sparse matmul summation order
    is bit-for-bit identical regardless of Python's per-process hash seed.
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

    rows, cols, vals = [], [], []
    for i, fl in enumerate(entity_features):
        tf = Counter(f for f in fl if f in vocab)
        for f in sorted(tf.keys()):
            cnt = tf[f]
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
    k_eff = min(knn_k, n_tr - 2)
    mask = np.zeros_like(K_tt, dtype=bool)
    idx = np.argpartition(-K_tt, kth=k_eff, axis=1)[:, :k_eff]
    mask[np.arange(n_tr)[:, None], idx] = True
    mask = mask | mask.T
    K_tt_s = np.where(mask, K_tt, 0.0)
    deg_tr = K_tt_s.sum(axis=1)
    isq_tr = np.where(deg_tr > 1e-12, 1.0 / np.sqrt(np.maximum(deg_tr, 1e-12)), 0.0)
    Kt_tt = 0.5 * (
        (K_tt_s * isq_tr[:, None]) * isq_tr[None, :]
        + ((K_tt_s * isq_tr[:, None]) * isq_tr[None, :]).T
    )

    K_at = np.maximum((Mn @ M_tr.T).toarray(), 0.0)
    for i in range(n_tr):
        K_at[i, i] = 0.0
    mask_a = np.zeros_like(K_at, dtype=bool)
    idx_a = np.argpartition(-K_at, kth=k_eff, axis=1)[:, :k_eff]
    mask_a[np.arange(N)[:, None], idx_a] = True
    K_at_s = np.where(mask_a, K_at, 0.0)
    deg_a = K_at_s.sum(axis=1)
    isq_a = np.where(deg_a > 1e-12, 1.0 / np.sqrt(np.maximum(deg_a, 1e-12)), 0.0)
    Kt_at = (K_at_s * isq_a[:, None]) * isq_tr[None, :]

    return Kt_tt, Kt_at, {
        "V_train": V,
        "iso_train": int((deg_tr < 1e-12).sum()),
        "iso_nontrain": int((deg_a[n_tr:] < 1e-12).sum()),
    }


def build_world_graph_prefix(
    items: List[Dict[str, Any]],
    wiki_all: Dict[str, Any],
    wd_all: Dict[str, Any],
    val_labels: Dict[str, Any],
    n_tr: int,
    eval_indices: List[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly train-only fail-closed world graph for first n_tr anchors + eval_indices."""
    sub_indices = list(range(n_tr)) + list(eval_indices)
    fc_phrases, fc_stems = s0.build_train_only_banlist(items, list(range(n_tr)))
    fc_re = _compile_ban_regex_deterministic(fc_phrases)

    feats_wk, feats_wd = [], []
    for idx in sub_indices:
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
        f_wd = []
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

    Kt_wk_tt, Kt_wk_at, _ = build_train_only_blocks_sym_loo_sorted(feats_wk, n_tr)
    Kt_wd_tt, Kt_wd_at, _ = build_train_only_blocks_sym_loo_sorted(feats_wd, n_tr)
    return bv4.fuse_blocks(Kt_wk_tt, Kt_wk_at, Kt_wd_tt, Kt_wd_at)


def verify_isolation_gate_5llm(Kt_tt: np.ndarray, Kt_at: np.ndarray, n_tr: int) -> Dict[str, Any]:
    """Assert exact 0.0 train & other-test drift across Coherence Capital & Pillar-1 solvers."""
    Kt_pert = Kt_at.copy()
    Kt_pert[n_tr] = np.roll(Kt_pert[n_tr], 11) * 0.5

    def _chk(name: str, Z0: np.ndarray, Z1: np.ndarray) -> Dict[str, float]:
        tr_d = float(np.max(np.abs(Z0[:n_tr] - Z1[:n_tr])))
        oth_d = float(np.max(np.abs(Z0[n_tr + 1 :] - Z1[n_tr + 1 :])))
        te0_d = float(np.max(np.abs(Z0[n_tr] - Z1[n_tr])))
        assert tr_d == 0.0 and oth_d == 0.0 and te0_d > 1e-4, (
            f"{name} isolation failed: tr={tr_d}, oth={oth_d}, te0={te0_d}"
        )
        return {"tr_drift": tr_d, "other_te_drift": oth_d, "pert_te0_diff": round(te0_d, 5)}

    out: Dict[str, Any] = {}
    for p in (0.5, 1.0):
        Z_anc, bath = solve_coherence_capital_lohe(Kt_tt, dim=64, p=p, steps=100, seed=42)
        assert bath.monotone_legal is True
        Z0 = insert_online_coherence_capital(Kt_at, bath, query_steps=40)
        Z1 = insert_online_coherence_capital(Kt_pert, bath, query_steps=40)
        out[f"coherence_capital_p={p}_symLOO"] = _chk(f"cc_p{p}_symLOO", Z0, Z1)
        out[f"coherence_capital_p={p}_anchor_eq"] = _chk(
            f"cc_p{p}_anchor_eq",
            np.vstack([Z_anc, Z0[n_tr:]]),
            np.vstack([Z_anc, Z1[n_tr:]]),
        )

    _, bath_cb = solve_coherence_capital_burg(Kt_tt, dim=64, beta=1.0, alpha=1.0, steps=80, seed=42)
    assert bath_cb.monotone_legal is True
    out["coherence_capital_burg"] = _chk(
        "cc_burg",
        insert_online_coherence_capital_burg(Kt_at, bath_cb, query_steps=40),
        insert_online_coherence_capital_burg(Kt_pert, bath_cb, query_steps=40),
    )

    Z_nys0, Z_nys0_anc = inductive_nystrom_with_anchors(Kt_tt, Kt_at, D=64, diffusion_t=0.5)
    Z_nys1, Z_nys1_anc = inductive_nystrom_with_anchors(Kt_tt, Kt_pert, D=64, diffusion_t=0.5)
    out["nystrom_t=0.5"] = _chk("nystrom", Z_nys0, Z_nys1)
    out["nystrom_t=0.5_anchor_eq"] = _chk("nystrom_anchor_eq", Z_nys0_anc, Z_nys1_anc)
    Z_n0, _, _ = solve_nematic_with_anchors(Kt_tt, Kt_at, dim=64, gamma_nem=10.0, train_steps=100, seed=42)
    Z_n1, _, _ = solve_nematic_with_anchors(Kt_tt, Kt_pert, dim=64, gamma_nem=10.0, train_steps=100, seed=42)
    out["nematic_lohe"] = _chk("nematic_lohe", Z_n0, Z_n1)

    Z_b0, bath_b0, _ = solve_burg_logdet_lohe(Kt_tt, Kt_at, dim=64, alpha=2.0, steps=100, seed=42)
    Z_b1 = insert_online_burg_lohe(Kt_pert, bath_b0)
    out["burg_lohe"] = _chk("burg_lohe", Z_b0, Z_b1)

    Z_r0, _ = solve_tikhonov_resolvent(Kt_tt, Kt_at, dim=64, delta=1.0, eta=0.05)
    Z_r1, _ = solve_tikhonov_resolvent(Kt_tt, Kt_pert, dim=64, delta=1.0, eta=0.05)
    out["tikh_resolvent"] = _chk("tikh_resolvent", Z_r0, Z_r1)

    Z_h0, _ = solve_tikhonov_heat_kernel(Kt_tt, Kt_at, dim=64, beta=2.0, eta=0.05)
    Z_h1, _ = solve_tikhonov_heat_kernel(Kt_tt, Kt_pert, dim=64, beta=2.0, eta=0.05)
    out["tikh_heat_kernel"] = _chk("tikh_heat_kernel", Z_h0, Z_h1)
    out["all_pass"] = True
    return out


def run_part3_r3d_cohort_b(n_repeats: int = 20) -> Dict[str, Any]:
    """Part 3: Zero-retuning cross-domain evaluation on R3D v3.2 Cohort B 2D_E7c (20x5 CV)."""
    t0 = time.perf_counter()
    cache = R3D_V3_ROOT / "cache"
    cohort_b_json = json.loads((cache / "r3d_v3_single_protein_cohort.json").read_text())
    items_b = cohort_b_json["items"]
    tgt_ids_b = sorted(set(it["target_chembl_id"] for it in items_b))
    tgt_to_y_b = {t: i for i, t in enumerate(tgt_ids_b)}
    y = np.array([tgt_to_y_b[it["target_chembl_id"]] for it in items_b], dtype=np.int64)
    clusters = np.array([int(it["cluster_id"]) for it in items_b], dtype=np.int64)
    C_cls = len(tgt_ids_b)
    N = len(y)

    feat2d = compute_2d_features_v1(items_b)
    repeats, split_diag = make_distinct_splits_all20_checked(
        y, clusters, feat2d["T4"], n_repeats=n_repeats, n_splits=5
    )

    # Strict inductive isolation gate on Cohort B repeat 0, fold 0
    tr0, te0 = repeats[0][0]
    K2_0, K2_et0 = kernel_2d_e7c_train_only(feat2d, tr0, te0)
    np.fill_diagonal(K2_0, 0.0)
    Kt_tt0, Kt_et0 = build_sym_loo_blocks(K2_0, K2_et0, knn_k=25)
    K_at0 = np.vstack([Kt_tt0, Kt_et0])
    Kt_et0_pert = Kt_et0.copy()
    Kt_et0_pert[0] = np.roll(Kt_et0_pert[0], 7) * 0.5
    K_at0_pert = np.vstack([Kt_tt0, Kt_et0_pert])
    n_tr0 = len(tr0)

    iso_b: Dict[str, Any] = {}
    for p in (0.5, 1.0):
        _, bath0 = solve_coherence_capital_lohe(Kt_tt0, dim=192, p=p, steps=200, seed=42)
        assert bath0.monotone_legal is True
        Z0 = insert_online_coherence_capital(K_at0, bath0, query_steps=40)
        Z1 = insert_online_coherence_capital(K_at0_pert, bath0, query_steps=40)
        tr_d = float(np.max(np.abs(Z0[:n_tr0] - Z1[:n_tr0])))
        oth_d = float(np.max(np.abs(Z0[n_tr0 + 1 :] - Z1[n_tr0 + 1 :])))
        te0_d = float(np.max(np.abs(Z0[n_tr0] - Z1[n_tr0])))
        assert tr_d == 0.0 and oth_d == 0.0 and te0_d > 1e-4
        iso_b[f"coherence_capital_p={p}"] = {
            "tr_drift": tr_d,
            "other_te_drift": oth_d,
            "pert_te0_diff": round(te0_d, 5),
        }
    iso_b["all_pass"] = True
    print(f"[Part 3 Cohort B] CI Gate T_iso PASS (0.00e+00 drift) | running {n_repeats}x5 CV...", flush=True)

    cls_counts = np.bincount(y, minlength=C_cls).astype(np.float64)
    item_bal_w = 1.0 / (C_cls * np.maximum(cls_counts[y], 1.0))
    uniq_cl = np.unique(clusters)
    cluster_members = [np.where(clusters == c)[0] for c in uniq_cl]
    cluster_bal_w = np.array([float(item_bal_w[m].sum()) for m in cluster_members], dtype=np.float64)
    cluster_bal_w /= cluster_bal_w.sum()

    solvers = (
        "rawknn",
        "lohe_g10",
        "lohe_auto_gamma",
        "burg_lohe_a3",
        "nys_t05",
        "tikh_resolvent",
        "tikh_nys_t00",
        "coherence_capital_p=0.5",
        "coherence_capital_p=1.0",
    )

    cbal_by_arm: Dict[str, List[np.ndarray]] = {s: [] for s in solvers}
    bal_by_arm: Dict[str, List[float]] = {s: [] for s in solvers}
    f1_by_arm: Dict[str, List[float]] = {s: [] for s in solvers}
    diag: Dict[str, List[float]] = {
        "gamma_nys": [],
        "gamma_cc_p05": [],
        "gamma_cc_p10": [],
        "PR_lohe_g10": [],
        "PR_lohe_auto_gamma": [],
        "PR_burg_lohe_a3": [],
        "PR_nys_t05": [],
        "PR_tikh_resolvent": [],
        "PR_tikh_nys_t00": [],
        "PR_cc_p05": [],
        "PR_cc_p10": [],
        "legal_cc_p05": [],
        "legal_cc_p10": [],
    }
    solve_sec: Dict[str, float] = {s: 0.0 for s in solvers}

    def _pred_z(Z: np.ndarray, n_tr: int, y_tr: np.ndarray) -> np.ndarray:
        Z_tr = row_l2(Z[:n_tr].astype(np.float64))
        Z_te = row_l2(Z[n_tr:].astype(np.float64))
        return knn10_predict_from_sim(Z_te @ Z_tr.T, y_tr, C_cls, k=10)

    for r in range(n_repeats):
        t_rep = time.perf_counter()
        lohe_seed = 42 + 17 * r
        preds = {s: np.zeros(N, dtype=np.int64) for s in solvers}

        for tr, te in repeats[r]:
            n_tr = len(tr)
            K2_tt, K2_et = kernel_2d_e7c_train_only(feat2d, tr, te)
            ts = time.perf_counter()
            preds["rawknn"][te] = knn10_predict_from_sim(K2_et, y[tr], C_cls, k=10)
            solve_sec["rawknn"] += time.perf_counter() - ts

            K0 = K2_tt.copy()
            np.fill_diagonal(K0, 0.0)
            Kt_tt, Kt_et = build_sym_loo_blocks(K0, K2_et, knn_k=25)
            K_at = np.vstack([Kt_tt, Kt_et])

            wf = bsd.water_filling_diagnostics(Kt_tt, gamma=10.0)
            diag["gamma_nys"].append(wf["gamma_nys"])

            ts = time.perf_counter()
            spec = bsd.spectral_tikhonov_bundle(Kt_tt, K_at, D=192, delta_res=1.0, beta_heat=2.0, eta=0.05)
            dt_spec = time.perf_counter() - ts
            solve_sec["nys_t05"] += dt_spec / 3.0
            solve_sec["tikh_resolvent"] += dt_spec / 3.0
            solve_sec["tikh_nys_t00"] += dt_spec / 3.0
            preds["nys_t05"][te] = _pred_z(spec["nys_t05"][0], n_tr, y[tr])
            preds["tikh_resolvent"][te] = _pred_z(spec["tikh_resolvent"][0], n_tr, y[tr])
            preds["tikh_nys_t00"][te] = _pred_z(spec["tikh_nys_t00"][0], n_tr, y[tr])
            diag["PR_nys_t05"].append(spec["nys_t05"][1])
            diag["PR_tikh_resolvent"].append(spec["tikh_resolvent"][1])
            diag["PR_tikh_nys_t00"].append(spec["tikh_nys_t00"][1])

            ts = time.perf_counter()
            Z_g10, info_g10 = bsd.inductive_lohe_det_query(Kt_tt, K_at, D=192, gamma_nem=10.0, seed=lohe_seed)
            solve_sec["lohe_g10"] += time.perf_counter() - ts
            preds["lohe_g10"][te] = _pred_z(Z_g10, n_tr, y[tr])
            diag["PR_lohe_g10"].append(info_g10["PR_train"])

            ts = time.perf_counter()
            Z_auto, info_auto = bsd.inductive_lohe_det_query(
                Kt_tt, K_at, D=192, gamma_nem=max(wf["gamma_nys"], 1.0), seed=lohe_seed
            )
            solve_sec["lohe_auto_gamma"] += time.perf_counter() - ts
            preds["lohe_auto_gamma"][te] = _pred_z(Z_auto, n_tr, y[tr])
            diag["PR_lohe_auto_gamma"].append(info_auto["PR_train"])

            ts = time.perf_counter()
            Z_burg, info_burg = bsd.inductive_burg_logdet_lohe(Kt_tt, K_at, D=192, alpha=3.0, seed=lohe_seed)
            solve_sec["burg_lohe_a3"] += time.perf_counter() - ts
            preds["burg_lohe_a3"][te] = _pred_z(Z_burg, n_tr, y[tr])
            diag["PR_burg_lohe_a3"].append(info_burg["PR_train"])

            for p_val, sname, gk, pk, lk in (
                (0.5, "coherence_capital_p=0.5", "gamma_cc_p05", "PR_cc_p05", "legal_cc_p05"),
                (1.0, "coherence_capital_p=1.0", "gamma_cc_p10", "PR_cc_p10", "legal_cc_p10"),
            ):
                ts = time.perf_counter()
                Z_cc, bath_cc = solve_coherence_capital_lohe(
                    Kt_tt, dim=192, p=p_val, steps=400, seed=lohe_seed, tol=1e-6, K_cross=K_at, query_steps=40
                )
                solve_sec[sname] += time.perf_counter() - ts
                assert bath_cc.monotone_legal is True
                preds[sname][te] = _pred_z(Z_cc, n_tr, y[tr])
                diag[gk].append(bath_cc.gamma_self)
                diag[pk].append(bsd.participation_ratio(Z_cc[:n_tr]))
                diag[lk].append(1.0 if bath_cc.monotone_legal else 0.0)

        for s in solvers:
            pred = preds[s]
            correct = (pred == y).astype(np.float64)
            cbal = np.empty(len(cluster_members), dtype=np.float64)
            for cj, mems in enumerate(cluster_members):
                wm = item_bal_w[mems]
                cbal[cj] = float(np.sum(wm * correct[mems]) / np.sum(wm))
            cbal_by_arm[s].append(cbal)
            bal_by_arm[s].append(float(balanced_accuracy_score(y, pred)))
            f1_by_arm[s].append(float(f1_score(y, pred, average="macro", zero_division=0)))

        if (r + 1) in (1, 5, 10, 15, n_repeats):
            print(
                f"  [Cohort B] repeat {r + 1:2d}/{n_repeats} ({time.perf_counter() - t_rep:.1f}s) | "
                f"cc_p1.0={np.mean(bal_by_arm['coherence_capital_p=1.0'])*100:.2f}% | "
                f"cc_p0.5={np.mean(bal_by_arm['coherence_capital_p=0.5'])*100:.2f}% | "
                f"g10={np.mean(bal_by_arm['lohe_g10'])*100:.2f}% | "
                f"nys={np.mean(bal_by_arm['nys_t05'])*100:.2f}% | "
                f"burg={np.mean(bal_by_arm['burg_lohe_a3'])*100:.2f}%",
                flush=True,
            )

    cbal_stack = {s: np.stack(cbal_by_arm[s], axis=0) for s in solvers}
    arm_summary = {}
    for s in solvers:
        bals = np.array(bal_by_arm[s])
        f1s = np.array(f1_by_arm[s])
        arm_summary[s] = {
            "bal_acc_mean": round(float(bals.mean()), 5),
            "bal_acc_split_sd": round(float(bals.std(ddof=1)) if len(bals) > 1 else 0.0, 5),
            "macro_f1_mean": round(float(f1s.mean()), 5),
            "total_solve_sec": round(solve_sec[s], 2),
        }

    contrast_specs = [
        ("cc_p1.0_vs_lohe_g10", "coherence_capital_p=1.0", "lohe_g10"),
        ("cc_p1.0_vs_lohe_auto_gamma", "coherence_capital_p=1.0", "lohe_auto_gamma"),
        ("cc_p1.0_vs_nys_t05", "coherence_capital_p=1.0", "nys_t05"),
        ("cc_p1.0_vs_tikh_resolvent", "coherence_capital_p=1.0", "tikh_resolvent"),
        ("cc_p1.0_vs_tikh_nys_t00", "coherence_capital_p=1.0", "tikh_nys_t00"),
        ("cc_p1.0_vs_burg_lohe_a3", "coherence_capital_p=1.0", "burg_lohe_a3"),
        ("cc_p1.0_vs_rawknn", "coherence_capital_p=1.0", "rawknn"),
        ("cc_p0.5_vs_lohe_g10", "coherence_capital_p=0.5", "lohe_g10"),
        ("cc_p0.5_vs_lohe_auto_gamma", "coherence_capital_p=0.5", "lohe_auto_gamma"),
        ("cc_p0.5_vs_nys_t05", "coherence_capital_p=0.5", "nys_t05"),
        ("cc_p0.5_vs_burg_lohe_a3", "coherence_capital_p=0.5", "burg_lohe_a3"),
    ]
    contrasts: Dict[str, Any] = {}
    p_two_list = []
    keys_order = []
    for idx, (cname, aa, ab) in enumerate(contrast_specs):
        t = two_level_cluster_test_v3(
            cbal_stack[aa], cbal_stack[ab], cluster_bal_w, n_boot=10000, seed=7100 + idx
        )
        # Recompute exact two-sided cluster sign-flip p-value directly for symmetric reporting
        delta_c = (cbal_stack[aa] - cbal_stack[ab]).mean(axis=0)
        obs = float(np.sum(cluster_bal_w * delta_c))
        rng_p = np.random.default_rng(17100 + idx)
        signs = rng_p.choice([-1.0, 1.0], size=(10000, len(cluster_bal_w)))
        perms = (signs * (cluster_bal_w[None, :] * delta_c[None, :])).sum(axis=1)
        p_two = float((1 + np.sum(np.abs(perms) >= abs(obs))) / 10001.0)
        contrasts[cname] = {
            "arm_a": aa,
            "arm_b": ab,
            "n_clusters": int(len(cluster_bal_w)),
            "mean_a": round(float(t["mean_a"]), 5),
            "mean_b": round(float(t["mean_b"]), 5),
            "diff_pp": round(float(t["diff"]) * 100.0, 2),
            "ci95_pp": [round(float(t["ci95"][0]) * 100.0, 2), round(float(t["ci95"][1]) * 100.0, 2)],
            "p_one_sided_signflip": round(float(t["p_one_sided_signflip"]), 6),
            "p_two_sided_signflip": round(p_two, 6),
        }
        keys_order.append(cname)
        p_two_list.append(p_two)

    adj_p = holm_adjust(p_two_list)
    for k, pa in zip(keys_order, adj_p):
        contrasts[k]["p_two_sided_holm"] = round(float(pa), 6)

    diag_summary = {k: round(float(np.mean(v)), 4) for k, v in diag.items()}
    diag_summary["gamma_cc_p05_over_gamma_nys"] = round(
        float(np.mean(diag["gamma_cc_p05"]) / max(float(np.mean(diag["gamma_nys"])), 1e-12)), 4
    )
    diag_summary["n_folds_total"] = int(n_repeats * 5)
    diag_summary["monotone_legal_rate_p05"] = float(np.mean(diag["legal_cc_p05"]))
    diag_summary["monotone_legal_rate_p10"] = float(np.mean(diag["legal_cc_p10"]))

    # Gate 0C: Assert exact reproduction of frozen R3D v3.2 baselines on Cohort B 2D_E7c
    gate_0c: Dict[str, Any] = {"checked": False}
    ref_v32_path = R3D_V3_ROOT / "results_r3d_v3_2_spectral_duality.json"
    if ref_v32_path.exists() and n_repeats == 20:
        ref_v32 = json.loads(ref_v32_path.read_text())["cohorts"]["cohort_b_single_protein"]["arms"]
        diffs = {}
        for s_ref in ("rawknn", "lohe_g10", "lohe_auto_gamma", "burg_lohe_a3", "nys_t05", "tikh_resolvent", "tikh_nys_t00"):
            d_val = abs(arm_summary[s_ref]["bal_acc_mean"] - ref_v32[f"2D_E7c__{s_ref}"]["bal_acc_mean"])
            assert d_val <= 1e-5, f"Gate 0C R3D v3.2 mismatch on {s_ref}: {d_val}"
            diffs[s_ref] = round(float(d_val), 8)
        gate_0c = {
            "checked": True,
            "all_pass": True,
            "max_abs_bal_acc_diff": max(diffs.values()),
            "per_baseline_abs_diff": diffs,
        }
        print(f"  [Gate 0C] Exact R3D v3.2 Cohort B reproduction PASS (max |Δ| = {gate_0c['max_abs_bal_acc_diff']:.2e})", flush=True)

    return {
        "cohort": "Cohort B — Expanded ChEMBL SINGLE PROTEIN Bioisosteres (N=597, 28 targets, 287 scaffold clusters)",
        "kernel": "2D_E7c (train-only ECFP4/2D Tanimoto, sym-LOO knn_k=25)",
        "protocol": f"{n_repeats}x5 strict novel-scaffold CV (max OOF ECFP4 < 0.40), D=192, kNN-10 cosine",
        "N": N,
        "n_classes": C_cls,
        "n_clusters": int(len(uniq_cl)),
        "chance_bal_acc": round(1.0 / C_cls, 5),
        "split_diagnostics": split_diag,
        "inductive_isolation_gate": iso_b,
        "gate_0c_r3d_v3_2_reproduction": gate_0c,
        "diagnostics": diag_summary,
        "arms": arm_summary,
        "cluster_contrasts_two_sided_holm": contrasts,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    t_all = time.perf_counter()
    print("=== Zero-Parameter Pure-Physics Coherence Capital Solver Benchmark ===", flush=True)

    # Load 5-LLM dataset and build fail-closed world coupling blocks
    cache = E6_ROOT / "cache"
    ds = json.load(open(cache / "v4_unified_dataset.json"))
    items = ds["items"]
    n_tr, n_va, n_leg = ds["n_train"], ds["n_val"], ds["n_legacy_test"]
    N_sub = n_tr + n_va + n_leg

    wiki_all = dict(json.load(open(cache / "wikipedia_raw.json")))
    wd_all = dict(json.load(open(cache / "wikidata_raw.json")))
    val_labels = dict(json.load(open(cache / "wikidata_value_labels.json")))

    Kt_tt, Kt_at = build_world_graph_prefix(
        items, wiki_all, wd_all, val_labels, n_tr=n_tr, eval_indices=list(range(n_tr, N_sub))
    )
    wf = water_filling_diagnostics(Kt_tt, gamma=10.0, dim=256)

    # Gate 0: Inductive isolation across ALL solvers
    iso_5llm = verify_isolation_gate_5llm(Kt_tt, Kt_at, n_tr)
    print(
        f"[Gate 0] 5-LLM Inductive Isolation PASS (all 0.0 drift) | "
        f"gamma_Nys={wf['gamma_nys']:.2f} (top256={wf['gamma_nys_top_dim']:.2f}, n_pos={int(wf['n_pos_eigs'])})",
        flush=True,
    )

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
    llm_cache = precompute_llm_target_cache(H_list, n_tr=n_tr, n_va=n_va, D_proj=192)

    # Verify fast evaluator matches Pillar-1 `bp.eval_5llms_split` bit-equivalently!
    Z_nys_ref = bv4.inductive_nystrom_sym_loo(Kt_tt, Kt_at, D=256, diffusion_t=0.5)
    m_fast, t1_f, t10_f = eval_5llms_split_fast(Z_nys_ref, n_tr, n_va, llm_cache, D_proj=192)
    m_orig, t1_o, t10_o = bp.eval_5llms_split(Z_nys_ref, Kt_tt, n_tr, n_va, H_list, D_proj=192)
    assert m_fast == m_orig, f"Fast evaluator mismatch: {m_fast} vs {m_orig}"
    assert float(np.max(np.abs(t1_f - t1_o))) < 1e-13
    assert float(np.max(np.abs(t10_f - t10_o))) < 1e-13
    print("[Gate 0] Fast 5-LLM Procrustes evaluator matches Pillar-1 `eval_5llms_split` EXACTLY (0.0 diff)!", flush=True)

    # =========================================================================
    # PART 1: EXACT 5-LLM WORLD GRAPH COMPARISON
    # =========================================================================
    print("\n--- Part 1: 5-LLM World Graph Comparison (n_tr=900, val=241, test=388, C=92) ---", flush=True)
    part1_solvers: Dict[str, Any] = {}
    te_t1_map: Dict[str, np.ndarray] = {}
    te_t10_map: Dict[str, np.ndarray] = {}

    def _record(
        name: str,
        family: str,
        readout: str,
        Z: np.ndarray,
        dt: float,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        m, te_t1, te_t10 = eval_5llms_split_fast(Z, n_tr, n_va, llm_cache, D_proj=192)
        m["family"] = family
        m["readout"] = readout
        m["solve_sec"] = round(dt, 3)
        if extra:
            m.update(extra)
        part1_solvers[name] = m
        te_t1_map[name] = te_t1
        te_t10_map[name] = te_t10
        print(
            f"  {name:38s} | PR={m['PR_train']:6.2f} | valT10={m['val_241']['top10']*100:5.2f}% | "
            f"testT1={m['test_388']['top1']*100:5.2f}% testT10={m['test_388']['top10']*100:5.2f}% | "
            f"combT10={m['combined_629']['top10']*100:5.2f}% | {dt:5.2f}s",
            flush=True,
        )
        return m

    # 1A. Exact Pillar-1 Baselines (symLOO) + matched anchor_eq for iterative & Nyström baselines
    t0 = time.perf_counter()
    Z_nys, Z_nys_anc = inductive_nystrom_with_anchors(Kt_tt, Kt_at, D=256, diffusion_t=0.5)
    dt_nys = time.perf_counter() - t0
    assert float(np.max(np.abs(Z_nys - Z_nys_ref))) == 0.0, "inductive_nystrom_with_anchors diverged from bv4!"
    _record("nystrom_t=0.5", "nystrom", "symLOO", Z_nys, dt_nys, {"eigh_calls": 1})

    t0 = time.perf_counter()
    Z_n10, _, info_n10 = solve_nematic_with_anchors(Kt_tt, Kt_at, dim=256, gamma_nem=10.0, seed=42)
    _record("nematic_lohe_g=10", "nematic_lohe", "symLOO", Z_n10, time.perf_counter() - t0, {"eigh_calls": 0, **info_n10})

    t0 = time.perf_counter()
    Z_na, Z_na_anc, info_na = solve_nematic_with_anchors(
        Kt_tt, Kt_at, dim=256, gamma_nem=wf["gamma_nys"], seed=42
    )
    dt_na = time.perf_counter() - t0
    _record(
        "nematic_lohe_auto_g=45.4",
        "nematic_lohe",
        "symLOO",
        Z_na,
        dt_na,
        {"eigh_calls": 1, "gamma_used": round(wf["gamma_nys"], 4), **info_na},
    )

    t0 = time.perf_counter()
    Z_res, _ = solve_tikhonov_resolvent(Kt_tt, Kt_at, dim=256, delta=1.0, eta=0.05)
    _record("tikh_resolvent_d=1.0", "resolvent", "symLOO", Z_res, time.perf_counter() - t0, {"eigh_calls": 1})

    t0 = time.perf_counter()
    Z_heat, _ = solve_tikhonov_heat_kernel(Kt_tt, Kt_at, dim=256, beta=2.0, eta=0.05)
    _record("tikh_heat_kernel_b=2.0", "heat_kernel", "symLOO", Z_heat, time.perf_counter() - t0, {"eigh_calls": 1})

    t0 = time.perf_counter()
    Z_burg, bath_burg, info_burg = solve_burg_logdet_lohe(Kt_tt, Kt_at, dim=256, alpha=2.0, steps=500, seed=42)
    dt_burg = time.perf_counter() - t0
    _record(
        "burg_logdet_lohe_a=2.0",
        "burg_lohe",
        "symLOO",
        Z_burg,
        dt_burg,
        {"eigh_calls": 0, "energy_delta": round(info_burg["energy_delta"], 5), "train_steps": int(info_burg["train_steps"])},
    )

    # NEW Coherence Capital Solvers across p grid (strictly eigh-free, CapitalLegal certified!)
    cc_baths: Dict[float, Any] = {}
    cc_z_sym: Dict[float, np.ndarray] = {}
    p_grid = (0.25, 0.5, 0.75, 1.0, 1.5)
    for p_val in p_grid:
        t0 = time.perf_counter()
        Z_cc, bath_cc = solve_coherence_capital_lohe(
            Kt_tt, dim=256, p=p_val, steps=400, seed=42, tol=1e-6, K_cross=Kt_at, query_steps=40
        )
        dt_cc = time.perf_counter() - t0
        assert bath_cc.monotone_legal is True, f"Monotone CapitalLegal failed at p={p_val}!"
        cc_baths[p_val] = bath_cc
        cc_z_sym[p_val] = Z_cc
        _record(
            f"coherence_capital_p={p_val}",
            "coherence_capital",
            "symLOO",
            Z_cc,
            dt_cc,
            {
                "eigh_calls": 0,
                "p": p_val,
                "gamma_self": round(bath_cc.gamma_self, 4),
                "gamma_self_over_gamma_nys": round(bath_cc.gamma_self / wf["gamma_nys"], 4),
                "I_phi": round(bath_cc.I_phi, 4),
                "PR_bath": round(bath_cc.pr, 2),
                "capital_init": round(bath_cc.capital_history[0], 4),
                "capital_final": round(bath_cc.capital_value, 4),
                "capital_gain_ratio": round(bath_cc.capital_value / max(bath_cc.capital_history[0], 1e-12), 2),
                "n_accepted_steps": bath_cc.n_accepted_steps,
                "n_rejected_steps": bath_cc.n_rejected_steps,
                "n_warmup_steps": bath_cc.n_warmup_steps,
                "monotone_legal": bath_cc.monotone_legal,
                "converged": bath_cc.converged,
                "final_rel_grad": round(bath_cc.final_rel_grad, 6),
            },
        )

    # Also evaluate Burg Coherence Capital (default beta=1.0, alpha=1.0)
    t0 = time.perf_counter()
    Z_ccb, bath_ccb = solve_coherence_capital_burg(
        Kt_tt, dim=256, beta=1.0, alpha=1.0, steps=300, seed=42, tol=1e-6, K_cross=Kt_at, query_steps=40
    )
    dt_ccb = time.perf_counter() - t0
    assert bath_ccb.monotone_legal is True
    _record(
        "coherence_capital_burg_b1_a1",
        "coherence_capital_burg",
        "symLOO",
        Z_ccb,
        dt_ccb,
        {
            "eigh_calls": 0,
            "beta": bath_ccb.beta,
            "alpha": bath_ccb.alpha,
            "eps": round(bath_ccb.eps, 4),
            "I_phi": round(bath_ccb.I_phi, 4),
            "log_det": round(bath_ccb.log_det, 4),
            "log_capital_init": round(bath_ccb.log_capital_history[0], 4),
            "log_capital_final": round(bath_ccb.log_capital, 4),
            "PR_bath": round(bath_ccb.pr, 2),
            "n_accepted_steps": bath_ccb.n_accepted_steps,
            "n_rejected_steps": bath_ccb.n_rejected_steps,
            "monotone_legal": bath_ccb.monotone_legal,
        },
    )

    # Strict val_241 selection for Coherence Capital (NO peeking at test_388!)
    cc_cands = [f"coherence_capital_p={p_val}" for p_val in p_grid]
    val_sel_cc = max(cc_cands, key=lambda k: part1_solvers[k]["val_241"]["top10"])
    print(f"  >> Strict val_241 selected Coherence Capital: {val_sel_cc} (valT10={part1_solvers[val_sel_cc]['val_241']['top10']*100:.2f}%)", flush=True)

    # 1B. Matched anchor_eq readout sensitivity ablation (STRICTLY FAIR: anchor_eq vs anchor_eq!)
    print("\n--- Part 1B: Matched `anchor_eq` Readout Ablation (Z_anchors on train + online on test) ---", flush=True)
    _record(
        "nystrom_t=0.5__anchor_eq",
        "nystrom_anchor_eq",
        "anchor_eq",
        Z_nys_anc,
        dt_nys,
        {"eigh_calls": 1},
    )
    _record(
        "nematic_lohe_auto_g=45.4__anchor_eq",
        "nematic_lohe_anchor_eq",
        "anchor_eq",
        np.vstack([Z_na_anc, Z_na[n_tr:]]),
        dt_na,
        {"eigh_calls": 1},
    )
    _record(
        "burg_logdet_lohe_a=2.0__anchor_eq",
        "burg_lohe_anchor_eq",
        "anchor_eq",
        np.vstack([bath_burg.Z_anc, Z_burg[n_tr:]]),
        dt_burg,
        {"eigh_calls": 0},
    )
    for p_val in (0.5, 1.0):
        b_cc = cc_baths[p_val]
        _record(
            f"coherence_capital_p={p_val}__anchor_eq",
            "coherence_capital_anchor_eq",
            "anchor_eq",
            np.vstack([b_cc.Z_anchors, cc_z_sym[p_val][n_tr:]]),
            part1_solvers[f"coherence_capital_p={p_val}"]["solve_sec"],
            {
                "eigh_calls": 0,
                "p": p_val,
                "gamma_self": round(b_cc.gamma_self, 4),
                "PR_bath": round(b_cc.pr, 2),
                "monotone_legal": b_cc.monotone_legal,
            },
        )

    # 1C. Multi-seed stability across 5 random init seeds at p = 0.5 and p = 1.0
    print("\n--- Part 1C: 5-Seed Init Stability (seeds = 42, 101, 202, 303, 404) ---", flush=True)
    seeds_5 = (42, 101, 202, 303, 404)
    multiseed: Dict[str, Any] = {}
    te_t10_5seed_sym: Dict[float, np.ndarray] = {}
    te_t10_5seed_anc: Dict[float, np.ndarray] = {}
    for p_val in (0.5, 1.0):
        runs_sym, runs_anc = [], []
        t10_sym_list, t10_anc_list = [], []
        for sd in seeds_5:
            if sd == 42:
                b_s = cc_baths[p_val]
                Z_s = cc_z_sym[p_val]
            else:
                Z_s, b_s = solve_coherence_capital_lohe(
                    Kt_tt, dim=256, p=p_val, steps=400, seed=sd, tol=1e-6, K_cross=Kt_at, query_steps=40
                )
            assert b_s.monotone_legal is True
            m_sym, _, t10_s = eval_5llms_split_fast(Z_s, n_tr, n_va, llm_cache, D_proj=192)
            m_anc, _, t10_a = eval_5llms_split_fast(
                np.vstack([b_s.Z_anchors, Z_s[n_tr:]]), n_tr, n_va, llm_cache, D_proj=192
            )
            t10_sym_list.append(t10_s)
            t10_anc_list.append(t10_a)
            runs_sym.append(
                {
                    "seed": sd,
                    "gamma_self": round(b_s.gamma_self, 4),
                    "PR_bath": round(b_s.pr, 2),
                    "monotone_legal": b_s.monotone_legal,
                    "val_top10": m_sym["val_241"]["top10"],
                    "test_top1": m_sym["test_388"]["top1"],
                    "test_top10": m_sym["test_388"]["top10"],
                    "comb_top10": m_sym["combined_629"]["top10"],
                }
            )
            runs_anc.append(
                {
                    "seed": sd,
                    "val_top10": m_anc["val_241"]["top10"],
                    "test_top1": m_anc["test_388"]["top1"],
                    "test_top10": m_anc["test_388"]["top10"],
                    "comb_top10": m_anc["combined_629"]["top10"],
                }
            )
        te_t10_5seed_sym[p_val] = np.mean(np.stack(t10_sym_list, axis=0), axis=0)
        te_t10_5seed_anc[p_val] = np.mean(np.stack(t10_anc_list, axis=0), axis=0)

        def _agg(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
            arr = np.array([r[key] for r in rows], dtype=np.float64)
            return {
                "mean": round(float(arr.mean()), 4),
                "sd": round(float(arr.std(ddof=1)), 4),
                "min": round(float(arr.min()), 4),
                "max": round(float(arr.max()), 4),
            }

        multiseed[f"p={p_val}"] = {
            "seeds": list(seeds_5),
            "all_monotone_legal": all(r["monotone_legal"] for r in runs_sym),
            "gamma_self": _agg(runs_sym, "gamma_self"),
            "PR_bath": _agg(runs_sym, "PR_bath"),
            "symLOO_summary": {
                "val_top10": _agg(runs_sym, "val_top10"),
                "test_top1": _agg(runs_sym, "test_top1"),
                "test_top10": _agg(runs_sym, "test_top10"),
                "comb_top10": _agg(runs_sym, "comb_top10"),
            },
            "anchor_eq_summary": {
                "val_top10": _agg(runs_anc, "val_top10"),
                "test_top1": _agg(runs_anc, "test_top1"),
                "test_top10": _agg(runs_anc, "test_top10"),
                "comb_top10": _agg(runs_anc, "comb_top10"),
            },
            "per_seed_symLOO": runs_sym,
            "per_seed_anchor_eq": runs_anc,
        }
        print(
            f"  p={p_val} (5 seeds, all_legal={multiseed[f'p={p_val}']['all_monotone_legal']}) | "
            f"gamma={multiseed[f'p={p_val}']['gamma_self']['mean']:.2f}±{multiseed[f'p={p_val}']['gamma_self']['sd']:.2f} | "
            f"symLOO testT10={multiseed[f'p={p_val}']['symLOO_summary']['test_top10']['mean']*100:.2f}±{multiseed[f'p={p_val}']['symLOO_summary']['test_top10']['sd']*100:.2f}% | "
            f"anchor_eq testT10={multiseed[f'p={p_val}']['anchor_eq_summary']['test_top10']['mean']*100:.2f}±{multiseed[f'p={p_val}']['anchor_eq_summary']['test_top10']['sd']*100:.2f}%",
            flush=True,
        )

    # 1D. Object-Cluster Paired CIs (C=92) + Holm-Bonferroni Adjustment on test_388
    test_objs = [items[i]["object"] for i in range(n_tr + n_va, N_sub)]

    def _run_contrast_family(specs: List[Tuple[str, str, str, str]], seed_base: int) -> Dict[str, Any]:
        out_c: Dict[str, Any] = {}
        pvals: List[float] = []
        keys: List[str] = []
        for idx, (label, arm_a, arm_b, metric) in enumerate(specs):
            vec_map = te_t10_map if metric == "top10" else te_t1_map
            res = bp.cluster_paired_ci(
                vec_map[arm_a], vec_map[arm_b], test_objs, n_boot=10000, seed=seed_base + idx
            )
            res["arm_a"] = arm_a
            res["arm_b"] = arm_b
            res["metric"] = metric
            out_c[label] = res
            pvals.append(res["p_two_sided_cluster"])
            keys.append(label)
        adj = holm_adjust(pvals)
        for k, pa in zip(keys, adj):
            out_c[k]["p_two_sided_holm"] = round(float(pa), 6)
        return out_c

    primary_specs: List[Tuple[str, str, str, str]] = [
        ("cc_p1.0_vs_nystrom_t0.5_top10", "coherence_capital_p=1.0", "nystrom_t=0.5", "top10"),
        ("cc_p1.0_vs_nystrom_t0.5_top1", "coherence_capital_p=1.0", "nystrom_t=0.5", "top1"),
        ("cc_p1.0_vs_nematic_auto_top10", "coherence_capital_p=1.0", "nematic_lohe_auto_g=45.4", "top10"),
        ("cc_p1.0_vs_nematic_auto_top1", "coherence_capital_p=1.0", "nematic_lohe_auto_g=45.4", "top1"),
        ("cc_p1.0_vs_nematic_g10_top10", "coherence_capital_p=1.0", "nematic_lohe_g=10", "top10"),
        ("cc_p0.5_vs_nystrom_t0.5_top10", "coherence_capital_p=0.5", "nystrom_t=0.5", "top10"),
        ("cc_p0.5_vs_nystrom_t0.5_top1", "coherence_capital_p=0.5", "nystrom_t=0.5", "top1"),
        ("cc_p0.5_vs_nematic_auto_top10", "coherence_capital_p=0.5", "nematic_lohe_auto_g=45.4", "top10"),
        ("cc_p0.5_vs_nematic_auto_top1", "coherence_capital_p=0.5", "nematic_lohe_auto_g=45.4", "top1"),
        ("cc_p0.5_vs_nematic_g10_top10", "coherence_capital_p=0.5", "nematic_lohe_g=10", "top10"),
    ]
    if val_sel_cc not in ("coherence_capital_p=0.5", "coherence_capital_p=1.0"):
        primary_specs.extend(
            [
                ("cc_valsel_vs_nystrom_t0.5_top10", val_sel_cc, "nystrom_t=0.5", "top10"),
                ("cc_valsel_vs_nematic_auto_top10", val_sel_cc, "nematic_lohe_auto_g=45.4", "top10"),
            ]
        )
    contrasts_primary = _run_contrast_family(primary_specs, seed_base=501)

    anchor_specs = [
        ("cc_p1.0_anc_vs_nystrom_anc_top10", "coherence_capital_p=1.0__anchor_eq", "nystrom_t=0.5__anchor_eq", "top10"),
        ("cc_p1.0_anc_vs_nystrom_anc_top1", "coherence_capital_p=1.0__anchor_eq", "nystrom_t=0.5__anchor_eq", "top1"),
        ("cc_p1.0_anc_vs_nematic_auto_anc_top10", "coherence_capital_p=1.0__anchor_eq", "nematic_lohe_auto_g=45.4__anchor_eq", "top10"),
        ("cc_p1.0_anc_vs_burg_a2_anc_top10", "coherence_capital_p=1.0__anchor_eq", "burg_logdet_lohe_a=2.0__anchor_eq", "top10"),
        ("cc_p0.5_anc_vs_nystrom_anc_top10", "coherence_capital_p=0.5__anchor_eq", "nystrom_t=0.5__anchor_eq", "top10"),
        ("cc_p0.5_anc_vs_nematic_auto_anc_top10", "coherence_capital_p=0.5__anchor_eq", "nematic_lohe_auto_g=45.4__anchor_eq", "top10"),
    ]
    contrasts_anchor = _run_contrast_family(anchor_specs, seed_base=601)

    # 5-seed-mean paired cluster contrasts (P2-1: verifies contrasts are not an artifact of seed=42)
    te_t10_map["cc_p0.5_5seed_sym"] = te_t10_5seed_sym[0.5]
    te_t10_map["cc_p1.0_5seed_sym"] = te_t10_5seed_sym[1.0]
    te_t10_map["cc_p0.5_5seed_anc"] = te_t10_5seed_anc[0.5]
    te_t10_map["cc_p1.0_5seed_anc"] = te_t10_5seed_anc[1.0]
    multiseed_specs = [
        ("cc_p0.5_5seed_sym_vs_nystrom_t0.5_top10", "cc_p0.5_5seed_sym", "nystrom_t=0.5", "top10"),
        ("cc_p1.0_5seed_sym_vs_nystrom_t0.5_top10", "cc_p1.0_5seed_sym", "nystrom_t=0.5", "top10"),
        ("cc_p0.5_5seed_anc_vs_nystrom_anc_top10", "cc_p0.5_5seed_anc", "nystrom_t=0.5__anchor_eq", "top10"),
        ("cc_p1.0_5seed_anc_vs_nystrom_anc_top10", "cc_p1.0_5seed_anc", "nystrom_t=0.5__anchor_eq", "top10"),
    ]
    contrasts_5seed = _run_contrast_family(multiseed_specs, seed_base=701)

    print("\n--- Part 1D: Object-Cluster Paired Contrasts on test_388 (C=92, Holm-adjusted) ---", flush=True)
    for k, v in contrasts_primary.items():
        print(
            f"  [symLOO]    {k:38s}: Δ={v['diff_pp']:+6.2f} pp, CI={v['ci95_pp']}, "
            f"p_2s={v['p_two_sided_cluster']:.4f}, p_holm={v['p_two_sided_holm']:.4f}",
            flush=True,
        )
    for k, v in contrasts_anchor.items():
        print(
            f"  [anchor_eq] {k:38s}: Δ={v['diff_pp']:+6.2f} pp, CI={v['ci95_pp']}, "
            f"p_2s={v['p_two_sided_cluster']:.4f}, p_holm={v['p_two_sided_holm']:.4f}",
            flush=True,
        )
    for k, v in contrasts_5seed.items():
        print(
            f"  [5-seed]    {k:38s}: Δ={v['diff_pp']:+6.2f} pp, CI={v['ci95_pp']}, "
            f"p_2s={v['p_two_sided_cluster']:.4f}, p_holm={v['p_two_sided_holm']:.4f}",
            flush=True,
        )

    # =========================================================================
    # PART 2A: 10^6x SCALE-INVARIANCE STRESS TEST (c in {1e-3, 1.0, 1e3})
    # =========================================================================
    print("\n--- Part 2A: 10^6x Scale-Invariance Stress Test on 5-LLM (c in {1e-3, 1.0, 1e3}) ---", flush=True)
    scales = (1e-3, 1.0, 1e3)
    scale_stress: Dict[str, Any] = {}
    for solver_tag in ("nematic_lohe_g=10", "nematic_lohe_fixed_g=45.4", "coherence_capital_p=0.5", "coherence_capital_p=1.0"):
        scale_stress[solver_tag] = {}
        ref_Z = None
        ref_gamma = None
        ref_pr = None
        for c in scales:
            c_key = f"c={c:g}"
            K_tt_c = c * Kt_tt
            K_at_c = c * Kt_at
            if solver_tag == "nematic_lohe_g=10":
                Z_c, _, _ = solve_nematic_with_anchors(K_tt_c, K_at_c, dim=256, gamma_nem=10.0, seed=42)
                gamma_c = 10.0
                pr_c = participation_ratio(Z_c[:n_tr])
                legal_c = None
            elif solver_tag == "nematic_lohe_fixed_g=45.4":
                Z_c, _, _ = solve_nematic_with_anchors(K_tt_c, K_at_c, dim=256, gamma_nem=wf["gamma_nys"], seed=42)
                gamma_c = wf["gamma_nys"]
                pr_c = participation_ratio(Z_c[:n_tr])
                legal_c = None
            else:
                p_val = 0.5 if solver_tag.endswith("0.5") else 1.0
                Z_c, bath_c = solve_coherence_capital_lohe(
                    K_tt_c, dim=256, p=p_val, steps=400, seed=42, tol=1e-6, K_cross=K_at_c, query_steps=40
                )
                assert bath_c.monotone_legal is True
                gamma_c = bath_c.gamma_self
                pr_c = bath_c.pr
                legal_c = bath_c.monotone_legal

            m_c, _, _ = eval_5llms_split_fast(Z_c, n_tr, n_va, llm_cache, D_proj=192)
            if c == 1.0:
                ref_Z = Z_c
                ref_gamma = gamma_c
                ref_pr = pr_c
            scale_stress[solver_tag][c_key] = {
                "scale": c,
                "gamma_eff": round(gamma_c, 6),
                "PR_train": m_c["PR_train"],
                "PR_bath": round(pr_c, 4),
                "val_top10": m_c["val_241"]["top10"],
                "test_top1": m_c["test_388"]["top1"],
                "test_top10": m_c["test_388"]["top10"],
                "comb_top10": m_c["combined_629"]["top10"],
                "monotone_legal": legal_c,
                "_Z": Z_c,
                "_gamma_raw": gamma_c,
                "_pr_raw": pr_c,
            }

        # Compare c=1e-3 and c=1e3 directly against c=1.0
        Z_1 = scale_stress[solver_tag]["c=1"]["_Z"]
        g_1 = scale_stress[solver_tag]["c=1"]["_gamma_raw"]
        pr_1 = scale_stress[solver_tag]["c=1"]["_pr_raw"]
        for c in scales:
            c_key = f"c={c:g}"
            entry = scale_stress[solver_tag][c_key]
            z_diff = float(np.max(np.abs(entry["_Z"] - Z_1)))
            g_scaled_diff = abs(entry["_gamma_raw"] / c - g_1)
            pr_diff = abs(entry["_pr_raw"] - pr_1)
            entry["max_abs_Z_diff_vs_c1"] = z_diff
            entry["abs_gamma_over_c_diff_vs_c1"] = g_scaled_diff
            entry["rel_gamma_over_c_diff_vs_c1"] = g_scaled_diff / max(abs(g_1), 1e-12)
            entry["abs_PR_diff_vs_c1"] = pr_diff
            entry["rel_PR_diff_vs_c1"] = pr_diff / max(abs(pr_1), 1e-12)
            if solver_tag.startswith("coherence_capital"):
                assert z_diff < 1e-11, f"{solver_tag} scale invariance failed at {c_key}: {z_diff}"
                assert entry["rel_gamma_over_c_diff_vs_c1"] < 1e-11, (
                    f"{solver_tag} gamma scaling failed at {c_key}: {entry['rel_gamma_over_c_diff_vs_c1']}"
                )
                assert entry["rel_PR_diff_vs_c1"] < 1e-11, (
                    f"{solver_tag} PR invariance failed at {c_key}: {entry['rel_PR_diff_vs_c1']}"
                )
            del entry["_Z"], entry["_gamma_raw"], entry["_pr_raw"]
            print(
                f"  {solver_tag:28s} {c_key:8s} | PR={entry['PR_train']:6.2f} | "
                f"testT10={entry['test_top10']*100:5.2f}% | max|ΔZ|={z_diff:.2e} | γ={entry['gamma_eff']:.4g}",
                flush=True,
            )

    # =========================================================================
    # PART 2B: 4.5x GRAPH-SIZE SCALING STRESS TEST (N in {200, 450, 900})
    # =========================================================================
    print("\n--- Part 2B: 4.5x Graph-Size Scaling Stress Test (N in {200, 450, 900}, dim=128) ---", flush=True)
    test_slice = slice(n_tr + n_va, N_sub)
    test_indices = list(range(n_tr + n_va, N_sub))
    size_scaling: Dict[str, Any] = {}
    for n_pref in (200, 450, 900):
        Kt_p_tt, Kt_p_at = build_world_graph_prefix(
            items, wiki_all, wd_all, val_labels, n_tr=n_pref, eval_indices=test_indices
        )
        wf_p = water_filling_diagnostics(Kt_p_tt, gamma=10.0, dim=128)

        Z_p_nys = bv4.inductive_nystrom_sym_loo(Kt_p_tt, Kt_p_at, D=128, diffusion_t=0.5)
        Z_p_g10, _, _ = solve_nematic_with_anchors(Kt_p_tt, Kt_p_at, dim=128, gamma_nem=10.0, seed=42)
        Z_p_cc05, bath_p05 = solve_coherence_capital_lohe(
            Kt_p_tt, dim=128, p=0.5, steps=400, seed=42, tol=1e-6, K_cross=Kt_p_at, query_steps=40
        )
        Z_p_cc10, bath_p10 = solve_coherence_capital_lohe(
            Kt_p_tt, dim=128, p=1.0, steps=400, seed=42, tol=1e-6, K_cross=Kt_p_at, query_steps=40
        )
        assert bath_p05.monotone_legal and bath_p10.monotone_legal

        e_nys = eval_5llms_test_only_fast(Z_p_nys[:n_pref], Z_p_nys[n_pref:], H_list, n_pref, test_slice, D_proj=128)
        e_g10 = eval_5llms_test_only_fast(Z_p_g10[:n_pref], Z_p_g10[n_pref:], H_list, n_pref, test_slice, D_proj=128)
        e_cc05 = eval_5llms_test_only_fast(Z_p_cc05[:n_pref], Z_p_cc05[n_pref:], H_list, n_pref, test_slice, D_proj=128)
        e_cc10 = eval_5llms_test_only_fast(Z_p_cc10[:n_pref], Z_p_cc10[n_pref:], H_list, n_pref, test_slice, D_proj=128)

        size_scaling[f"N={n_pref}"] = {
            "N_train": n_pref,
            "n_pos_eigs": int(wf_p["n_pos_eigs"]),
            "gamma_nys_ref_eigh": round(wf_p["gamma_nys"], 4),
            "wf_pr_g10": round(wf_p["wf_pr"], 2),
            "nystrom_t=0.5": e_nys,
            "nematic_lohe_g=10": e_g10,
            "coherence_capital_p=0.5": {
                **e_cc05,
                "gamma_self": round(bath_p05.gamma_self, 4),
                "gamma_self_over_gamma_nys": round(bath_p05.gamma_self / wf_p["gamma_nys"], 4),
                "PR_bath": round(bath_p05.pr, 2),
                "monotone_legal": bath_p05.monotone_legal,
            },
            "coherence_capital_p=1.0": {
                **e_cc10,
                "gamma_self": round(bath_p10.gamma_self, 4),
                "gamma_self_over_gamma_nys": round(bath_p10.gamma_self / wf_p["gamma_nys"], 4),
                "PR_bath": round(bath_p10.pr, 2),
                "monotone_legal": bath_p10.monotone_legal,
            },
        }
        print(
            f"  N={n_pref:3d} | γ_Nys={wf_p['gamma_nys']:5.2f} | "
            f"cc_p0.5: γ={bath_p05.gamma_self:5.2f} (ratio={bath_p05.gamma_self/wf_p['gamma_nys']:.3f}) PR={e_cc05['PR_train']:5.1f} T10={e_cc05['top10']*100:5.2f}% | "
            f"cc_p1.0: γ={bath_p10.gamma_self:5.2f} PR={e_cc10['PR_train']:5.1f} T10={e_cc10['top10']*100:5.2f}% | "
            f"g10: PR={e_g10['PR_train']:5.1f} T10={e_g10['top10']*100:5.2f}% | "
            f"nys: PR={e_nys['PR_train']:5.1f} T10={e_nys['top10']*100:5.2f}%",
            flush=True,
        )

    # =========================================================================
    # PART 3: CROSS-DOMAIN ZERO-RETUNING GENERALIZATION (R3D COHORT B 20x5 CV)
    # =========================================================================
    print("\n--- Part 3: Cross-Domain Zero-Retuning Generalization (R3D v3.2 Cohort B 2D_E7c, 20x5 CV) ---", flush=True)
    part3_res = run_part3_r3d_cohort_b(n_repeats=20)
    print("\n  Cohort B 2D_E7c (20x5 strict novel-scaffold CV, N=597, 28 targets, 287 clusters):", flush=True)
    for s, m in part3_res["arms"].items():
        print(
            f"    {s:26s}: bal_acc={m['bal_acc_mean']*100:5.2f}% ± {m['bal_acc_split_sd']*100:4.2f}% | "
            f"macro_f1={m['macro_f1_mean']*100:5.2f}% | {m['total_solve_sec']:5.1f}s",
            flush=True,
        )
    for k, v in part3_res["cluster_contrasts_two_sided_holm"].items():
        print(
            f"    contrast {k:28s}: Δ={v['diff_pp']:+6.2f} pp, CI={v['ci95_pp']}, "
            f"p_2s={v['p_two_sided_signflip']:.4f}, p_holm={v['p_two_sided_holm']:.4f}",
            flush=True,
        )

    payload = {
        "version": "coherence_capital_lohe_5llm_1.1.0",
        "single_thread_pinned": True,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "default"),
        "bench_code_sha256": sha256_file(Path(__file__)),
        "module_sha256": sha256_file(PM_ROOT / "zero_nn" / "coherence_capital.py"),
        "kt_tt_sha256": hashlib.sha256(Kt_tt.tobytes()).hexdigest(),
        "kt_at_sha256": hashlib.sha256(Kt_at.tobytes()).hexdigest(),
        "data_attribution_part3": "Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)",
        "inductive_isolation_gate_5llm": iso_5llm,
        "water_filling_world_graph_5llm": wf,
        "part1_5llm": {
            "n_train": n_tr,
            "n_val": n_va,
            "n_test": n_leg,
            "n_test_object_clusters": len(sorted(set(test_objs))),
            "dim": 256,
            "D_proj": 192,
            "val_selected_coherence_capital": val_sel_cc,
            "solvers": part1_solvers,
            "multiseed_5_stability": multiseed,
            "test388_cluster_contrasts_primary_symLOO": contrasts_primary,
            "test388_cluster_contrasts_anchor_eq": contrasts_anchor,
            "test388_cluster_contrasts_5seed_mean": contrasts_5seed,
        },
        "part2_scale_and_size_stress": {
            "scale_invariance_1e6x": scale_stress,
            "graph_size_scaling_4_5x": size_scaling,
        },
        "part3_cross_domain_r3d_cohort_b": part3_res,
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }

    out_path = E7_ROOT / "results_coherence_capital_lohe_5llm.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved -> {out_path} (total elapsed {payload['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

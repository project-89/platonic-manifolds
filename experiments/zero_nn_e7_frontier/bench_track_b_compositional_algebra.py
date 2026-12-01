#!/usr/bin/env python3
"""
Track B Compositional Algebra Benchmark Suite (v1.0.0 — Strictly CPU-Only, Pre-Registered).

Implements all three pre-registered parts locked in `PREREGISTRATION_TRACK_B_COMPOSITIONAL.md`:
  - Part B1: Algebraic Non-Commutativity Closure (permanently closing CONV-013 R2-P1-1) across
    n = 20 fresh disjoint seeds (52001..52020), matching DOF (24 DOF/op O(4)^4 vs 24 DOF/op SO(2)^24
    in O(48) and 32 DOF/op SO(2)^24 x O(1)^8 in O(56)), comparing closed-form analytical Procrustes
    against omniscient CPU gradient-optimized commuting oracles on BOTH pure multiplicative order
    holonomy (B1-a: 2-step AB vs BA & 3-step 6-permutation ABC) AND realistic additive-recurrent
    linguistic modifier composition (B1-b: [x, A, B] vs [x, B, A] raw vs Noun x Order interaction).
  - Part B2: Real-English Fiber-Bundle (`Base (+) Isometric Fiber`) + Unsupervised NPD Clause Folding
    on the frozen 50,257-token CC_dirJW_p0.5 atlas & 119.08M train-only trigram banks:
      (i)  LLM-aligned evaluation (strictly CPU-only GPT-2 L12 & Qwen2.5-1.5B L14, d_proj=256) on
           WT103 Post-1202 (33 articles), Role-100 (4x25), and Nested-60 (3x20 exact-BOW).
      (ii) Intrinsic Zero-LLM Role-Binding Readout (Tier 1 unsupervised trigram + Tier 2 real-English
           50K-atlas clause-calibrated orthogonal gauge & unsupervised NPD folding on strictly unseen
           40 test nouns & 16 test verbs, Depth-1 & Depth-2).
  - Part B3: Analytical Signed Reflection Operator R_not in O(128) (det = -1, R_not^2 = I) fitted
    strictly on 60 pure-lexical calibration antonyms, rank k* locked on 20 disjoint validation
    antonyms, tested on 40 strictly unseen held-out antonyms (80 bidirectional word & sentence
    triplets), double-negation exact involution (<= 1e-14), antonym-vs-synonym specificity, and
    neutral concrete-noun preservation controls.

Zero neural networks, zero backpropagation, zero autograd, zero SGD, and zero LLM tuning in ALL
Zero-NN methods. (PyTorch CPU gradient optimization is used strictly for the adversarial commuting
upper-bound oracle comparators in Part B1 to mirror Claude Fable 5.2's R2-P1-1 attack.)
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# Strictly enforce CPU-only execution (never touch MPS/CUDA so GPU stays 100% free!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
torch.set_num_threads(min(8, os.cpu_count() or 4))
CPU_DEVICE = torch.device("cpu")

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
TOK_PATH = (
    ROOT.parent.parent
    / "coherence-lattice-compression"
    / "results"
    / "gate20a_v2_dryrun_svd"
    / "wikitext103_gpt2_tokens.pt"
)
CACHE_DIR = ROOT / "cache"
CAL_JSON = ROOT / "val_calibration_organ4_procrustes_50k.json"
PREREG_MD = ROOT / "PREREGISTRATION_TRACK_B_COMPOSITIONAL.md"
OUT_JSON = ROOT / "results_track_b_compositional_algebra.json"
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
    fit_commuting_signed_orthogonal,
    fit_procrustes_orthogonal,
    fit_rigid_procrustes,
    fold_sequence_with_r_super,
    holm_adjust,
    max_orthogonality_error,
    max_pairwise_commutator,
    real_schur_torus_basis,
    row_l2_normalize,
    transport_sentence_bidirectional_gauge,
)
from organ4_pillar1_r_super_npd import exact_wilcoxon_signed_rank_two_sided
from bench_organ4_procrustes_50k import (
    cluster_paired_bootstrap_ci,
    eval_2x2_match,
    eval_2x2_shift_removed,
    eval_procrustes_retrieval,
    extract_clean_sentences_from_articles,
    group_split_into_wikipedia_articles,
    paired_bootstrap_ci,
    sha256_file,
    solve_full_bank_from_cached_stats,
)
from track_b_probes import (
    CAL_NOUNS_40,
    CAL_VERBS_16,
    TEST_NOUNS_40,
    TEST_VERBS_16,
    build_b2_intrinsic_role_splits,
    build_b3_antonym_splits,
    build_nested_clause_pairs_60,
    build_role_swap_pairs_100,
    verify_track_b_probe_hygiene,
)

EOS_ID = 50256
FRESH_SEEDS_B1 = list(range(52001, 52021))
N_BOOT = 10_000


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _center_unit(X: np.ndarray, mu: np.ndarray) -> np.ndarray:
    return row_l2_normalize(X - mu[None, :])


def _unsupervised_spherical_clusters(X_in: np.ndarray, n_clusters: int) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic furthest-point + spherical Lloyd clustering (zero labels)."""
    X = row_l2_normalize(np.asarray(X_in, dtype=np.float64))
    V = X.shape[0]
    first = int(np.argmax(np.linalg.norm(X, axis=1)))
    centers = [X[first].copy()]
    for _ in range(1, n_clusters):
        C_mat = np.vstack(centers)
        nxt = int(np.argmin(np.max(X @ C_mat.T, axis=1)))
        centers.append(X[nxt].copy())
    C_mat = np.vstack(centers)
    assign = np.zeros(V, dtype=np.int64)
    for _ in range(40):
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
    return assign, C_mat


# =============================================================================
# PART B1: Algebraic Non-Commutativity Closure (Closing CONV-013 R2-P1-1)
# =============================================================================

def _random_so_k(rng: np.random.Generator, k: int) -> np.ndarray:
    A = rng.standard_normal((k, k))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    Q = Q * signs[None, :]
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] *= -1.0
    return Q.astype(np.float64)


def _fit_block_o4x4(M: np.ndarray) -> np.ndarray:
    """Closed-form exact maximizer of tr(R^T M) over block-diagonal O(4)^4 subset O(16) (24 DOF/op)."""
    d = M.shape[0]
    assert d % 4 == 0
    R = np.zeros((d, d), dtype=np.float64)
    for b in range(0, d, 4):
        R[b : b + 4, b : b + 4] = fit_procrustes_orthogonal(M[b : b + 4, b : b + 4])
    return R


def _fit_b1a_alternating_procrustes(
    cal_1: List[Tuple[int, np.ndarray, np.ndarray]],
    cal_2: List[Tuple[int, int, np.ndarray, np.ndarray]],
    k_ops: int,
    d: int,
    mode: str,
    seed: int,
    n_sweeps: int = 24,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Closed-form backtracking alternating Procrustes on pure multiplicative actions
    x @ R_a (1-step) and x @ R_a @ R_b (2-step). Zero backprop, zero SGD!
    Modes: 'block_o4x4' (24 DOF), 'full_o16' (120 DOF), 'comm_heuristic_o16' (6 rot + 4 sign DOF).
    """
    # Initialize directly from 1-step anchors via closed-form Procrustes
    M1 = [np.zeros((d, d), dtype=np.float64) for _ in range(k_ops)]
    for a, x, y in cal_1:
        M1[a] += np.outer(x, y)

    Q_ab = None
    if mode == "comm_heuristic_o16":
        R_init_0 = fit_procrustes_orthogonal(M1[0] + 1e-4 * np.eye(d))
        Q_ab = real_schur_torus_basis(R_init_0)
        R_ops = np.stack([
            fit_commuting_signed_orthogonal(M1[k] + 1e-4 * np.eye(d), Q_basis=Q_ab, n_sign_axes=4)
            for k in range(k_ops)
        ])
    elif mode == "block_o4x4":
        R_ops = np.stack([_fit_block_o4x4(M1[k] + 1e-4 * np.eye(d)) for k in range(k_ops)])
    else:
        R_ops = np.stack([fit_procrustes_orthogonal(M1[k] + 1e-4 * np.eye(d)) for k in range(k_ops)])

    # Pre-stack arrays per (a, b) pair for fast exact vectorized objective & updates
    X1_by_k = [np.array([x for a, x, _ in cal_1 if a == k], dtype=np.float64) for k in range(k_ops)]
    Y1_by_k = [np.array([y for a, _, y in cal_1 if a == k], dtype=np.float64) for k in range(k_ops)]
    pairs_map: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for a, b, x, y in cal_2:
        pairs_map.setdefault((a, b), ([], []))
        pairs_map[(a, b)][0].append(x)
        pairs_map[(a, b)][1].append(y)
    pairs_arr = {ab: (np.asarray(v[0], dtype=np.float64), np.asarray(v[1], dtype=np.float64)) for ab, v in pairs_map.items()}

    def _obj(R_cur: np.ndarray) -> float:
        tot = 0.0
        for k in range(k_ops):
            if len(X1_by_k[k]) > 0:
                tot += float(np.sum((X1_by_k[k] @ R_cur[k]) * Y1_by_k[k]))
        for (a, b), (Xab, Yab) in pairs_arr.items():
            tot += float(np.sum((Xab @ R_cur[a] @ R_cur[b]) * Yab))
        return tot

    cur_obj = _obj(R_ops)
    for _ in range(n_sweeps):
        improved = False
        for k in range(k_ops):
            M_k = np.zeros((d, d), dtype=np.float64)
            if len(X1_by_k[k]) > 0:
                M_k += X1_by_k[k].T @ Y1_by_k[k]
            for (a, b), (Xab, Yab) in pairs_arr.items():
                if a == k and b != k:
                    M_k += Xab.T @ (Yab @ R_ops[b].T)
                elif b == k and a != k:
                    M_k += (Xab @ R_ops[a]).T @ Yab
            for damp in (0.0, 0.5, 2.0, 8.0):
                M_try = M_k + damp * R_ops[k]
                if mode == "block_o4x4":
                    Rk = _fit_block_o4x4(M_try)
                elif mode == "comm_heuristic_o16":
                    Rk = fit_commuting_signed_orthogonal(M_try, Q_basis=Q_ab, n_sign_axes=4)
                else:
                    Rk = fit_procrustes_orthogonal(M_try)
                R_old = R_ops[k]
                R_ops[k] = Rk
                co = _obj(R_ops)
                if co >= cur_obj - 1e-12:
                    if co > cur_obj + 1e-10:
                        improved = True
                    cur_obj = co
                    break
                R_ops[k] = R_old
        if not improved:
            break
    return R_ops, Q_ab


def _fit_b1_commuting_gradient_oracle(
    d_in: int,
    d_comm: int,
    n_rot_planes: int,
    n_sign_axes: int,
    k_ops: int,
    *,
    b1a_X1: np.ndarray,
    b1a_a1: np.ndarray,
    b1a_Y1: np.ndarray,
    b1a_X2: np.ndarray,
    b1a_a2: np.ndarray,
    b1a_b2: np.ndarray,
    b1a_Y2: np.ndarray,
    b1b_Z_all: np.ndarray,
    b1b_seqs: List[Tuple[int, int, int, np.ndarray]],
    seed: int,
    steps: int = 220,
) -> Dict[str, Any]:
    """
    Adversarial Omniscient Commuting Upper-Bound Oracle (CPU PyTorch Adam, mirroring Fable R2-P1-1!):
    Optimizes a shared orthogonal basis Q = exp(S - S^T) in SO(d_comm), all n_rot_planes rotation
    angles per operator, all n_sign_axes sign flips in O(1)^{n_sign_axes}, AND learnable lifting
    P_in in R^{d_in x d_comm} and readout P_out in R^{d_comm x d_in} directly on the ground-truth targets!
    Constructs exact commuting operators R_k = Q^T diag(SO(2)^{n_rot_planes}, O(1)^{n_sign_axes}) Q
    in float64 at evaluation time (exact ||[R_a, R_b]||_F <= 1e-13).
    """
    assert 2 * n_rot_planes + n_sign_axes == d_comm
    torch.manual_seed(int(seed))

    def _build_comm_mats(
        S_raw: torch.Tensor,
        thetas: torch.Tensor,
        sign_logits: Optional[torch.Tensor],
        hard_signs: bool = False,
    ) -> torch.Tensor:
        A_skew = 0.5 * (S_raw - S_raw.T)
        Q = torch.linalg.matrix_exp(A_skew)  # exact SO(d_comm)
        D_mats = torch.zeros((k_ops, d_comm, d_comm), dtype=torch.float64)
        c = torch.cos(thetas)  # (k_ops, n_rot)
        s = torch.sin(thetas)  # (k_ops, n_rot)
        for j in range(n_rot_planes):
            idx = 2 * j
            D_mats[:, idx, idx] = c[:, j]
            D_mats[:, idx, idx + 1] = s[:, j]
            D_mats[:, idx + 1, idx] = -s[:, j]
            D_mats[:, idx + 1, idx + 1] = c[:, j]
        if n_sign_axes > 0 and sign_logits is not None:
            if hard_signs:
                sv = torch.where(sign_logits >= 0.0, 1.0, -1.0)
            else:
                # Straight-through sign for optimization, exact +/-1 at eval
                soft = torch.tanh(2.0 * sign_logits)
                hard = torch.where(sign_logits >= 0.0, 1.0, -1.0)
                sv = soft + (hard - soft).detach()
            base = 2 * n_rot_planes
            for j in range(n_sign_axes):
                D_mats[:, base + j, base + j] = sv[:, j]
        return Q.T.unsqueeze(0) @ D_mats @ Q.unsqueeze(0)

    # ---- Fit Oracle for B1-a (pure multiplicative holonomy) ----
    S_a = torch.nn.Parameter(0.1 * torch.randn(d_comm, d_comm, dtype=torch.float64))
    th_a = torch.nn.Parameter(0.5 * torch.randn(k_ops, n_rot_planes, dtype=torch.float64))
    sg_a = torch.nn.Parameter(0.3 * torch.randn(k_ops, n_sign_axes, dtype=torch.float64)) if n_sign_axes > 0 else None
    P_in_a = torch.nn.Parameter(torch.zeros(d_in, d_comm, dtype=torch.float64))
    P_out_a = torch.nn.Parameter(torch.zeros(d_comm, d_in, dtype=torch.float64))
    with torch.no_grad():
        P_in_a[:, :d_in].copy_(torch.eye(d_in, dtype=torch.float64))
        P_out_a[:d_in, :].copy_(torch.eye(d_in, dtype=torch.float64))
        P_in_a.add_(0.05 * torch.randn_like(P_in_a))
        P_out_a.add_(0.05 * torch.randn_like(P_out_a))

    params_a = [S_a, th_a, P_in_a, P_out_a] + ([sg_a] if sg_a is not None else [])
    opt_a = torch.optim.Adam(params_a, lr=0.04)

    X1_t = torch.from_numpy(b1a_X1.astype(np.float64))
    a1_t = torch.from_numpy(b1a_a1.astype(np.int64))
    Y1_t = torch.from_numpy(b1a_Y1.astype(np.float64))
    X2_t = torch.from_numpy(b1a_X2.astype(np.float64))
    a2_t = torch.from_numpy(b1a_a2.astype(np.int64))
    b2_t = torch.from_numpy(b1a_b2.astype(np.int64))
    Y2_t = torch.from_numpy(b1a_Y2.astype(np.float64))

    for _ in range(steps):
        opt_a.zero_grad()
        Rm = _build_comm_mats(S_a, th_a, sg_a, hard_signs=False)
        h1 = torch.einsum("ni,nij->nj", X1_t @ P_in_a, Rm[a1_t]) @ P_out_a
        h2a = torch.einsum("ni,nij->nj", X2_t @ P_in_a, Rm[a2_t])
        h2 = torch.einsum("ni,nij->nj", h2a, Rm[b2_t]) @ P_out_a
        loss = torch.mean((h1 - Y1_t) ** 2) + torch.mean((h2 - Y2_t) ** 2)
        loss.backward()
        opt_a.step()

    with torch.no_grad():
        R_a_np = _build_comm_mats(S_a, th_a, sg_a, hard_signs=True).numpy()
        P_in_a_np = P_in_a.numpy().copy()
        P_out_a_np = P_out_a.numpy().copy()

    # ---- Fit Oracle for B1-b (additive-recurrent [x, A, B] with nonzero Z[A], Z[B]) ----
    # Note: operator slot k_ops is the noun operator R_x; slots 0..k_ops-1 are modifiers A, B
    k_tot = k_ops + 1
    S_b = torch.nn.Parameter(0.1 * torch.randn(d_comm, d_comm, dtype=torch.float64))
    th_b = torch.nn.Parameter(0.5 * torch.randn(k_tot, n_rot_planes, dtype=torch.float64))
    sg_b = torch.nn.Parameter(0.3 * torch.randn(k_tot, n_sign_axes, dtype=torch.float64)) if n_sign_axes > 0 else None
    P_in_b = torch.nn.Parameter(torch.zeros(d_in, d_comm, dtype=torch.float64))
    P_out_b = torch.nn.Parameter(torch.zeros(d_comm, d_in, dtype=torch.float64))
    with torch.no_grad():
        P_in_b[:, :d_in].copy_(torch.eye(d_in, dtype=torch.float64))
        P_out_b[:d_in, :].copy_(torch.eye(d_in, dtype=torch.float64))
        P_in_b.add_(0.05 * torch.randn_like(P_in_b))
        P_out_b.add_(0.05 * torch.randn_like(P_out_b))

    # Build helper for k_tot commuting matrices
    def _build_comm_mats_b(hard_signs: bool = False) -> torch.Tensor:
        A_skew = 0.5 * (S_b - S_b.T)
        Q = torch.linalg.matrix_exp(A_skew)
        D_mats = torch.zeros((k_tot, d_comm, d_comm), dtype=torch.float64)
        c, s = torch.cos(th_b), torch.sin(th_b)
        for j in range(n_rot_planes):
            idx = 2 * j
            D_mats[:, idx, idx] = c[:, j]
            D_mats[:, idx, idx + 1] = s[:, j]
            D_mats[:, idx + 1, idx] = -s[:, j]
            D_mats[:, idx + 1, idx + 1] = c[:, j]
        if n_sign_axes > 0 and sg_b is not None:
            if hard_signs:
                sv = torch.where(sg_b >= 0.0, 1.0, -1.0)
            else:
                soft = torch.tanh(2.0 * sg_b)
                hard = torch.where(sg_b >= 0.0, 1.0, -1.0)
                sv = soft + (hard - soft).detach()
            base = 2 * n_rot_planes
            for j in range(n_sign_axes):
                D_mats[:, base + j, base + j] = sv[:, j]
        return Q.T.unsqueeze(0) @ D_mats @ Q.unsqueeze(0)

    params_b = [S_b, th_b, P_in_b, P_out_b] + ([sg_b] if sg_b is not None else [])
    opt_b = torch.optim.Adam(params_b, lr=0.04)

    Z_t = torch.from_numpy(b1b_Z_all.astype(np.float64))
    xs_t = torch.tensor([s[0] for s in b1b_seqs], dtype=torch.long)
    as_t = torch.tensor([s[1] for s in b1b_seqs], dtype=torch.long)
    bs_t = torch.tensor([s[2] for s in b1b_seqs], dtype=torch.long)
    ys_t = torch.from_numpy(np.asarray([s[3] for s in b1b_seqs], dtype=np.float64))
    n_nouns_off = Z_t.shape[0] - k_ops

    for _ in range(steps):
        opt_b.zero_grad()
        Rm = _build_comm_mats_b(hard_signs=False)
        Rx = Rm[k_ops]
        zx = Z_t[xs_t] @ P_in_b
        za = Z_t[n_nouns_off + as_t] @ P_in_b
        zb = Z_t[n_nouns_off + bs_t] @ P_in_b
        h = (zx @ Rx) + za
        h = torch.einsum("ni,nij->nj", h, Rm[as_t]) + zb
        h = torch.einsum("ni,nij->nj", h, Rm[bs_t]) @ P_out_b
        loss = torch.mean((h - ys_t) ** 2)
        loss.backward()
        opt_b.step()

    with torch.no_grad():
        R_b_np = _build_comm_mats_b(hard_signs=True).numpy()
        P_in_b_np = P_in_b.numpy().copy()
        P_out_b_np = P_out_b.numpy().copy()

    return {
        "R_a": R_a_np,
        "P_in_a": P_in_a_np,
        "P_out_a": P_out_a_np,
        "R_b": R_b_np,
        "P_in_b": P_in_b_np,
        "P_out_b": P_out_b_np,
    }


def _fit_b1b_alternating_procrustes(
    Z_all: np.ndarray,
    cal_seqs: List[Tuple[int, int, int, np.ndarray]],
    cal_1_seqs: List[Tuple[int, int, np.ndarray]],
    k_ops: int,
    d: int,
    mode: str,
    seed: int,
    n_sweeps: int = 24,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Closed-form backtracking Gauss-Seidel alternating Procrustes for additive-recurrent [x, A, B]
    (h = ((Z[x] R_x + Z[A]) R_A + Z[B]) R_B), zero backprop, zero SGD.
    Slot `k_ops` is R_x (noun operator); slots `0..k_ops-1` are modifiers R_A, R_B.
    """
    rng = np.random.default_rng(int(seed) + 77)
    k_tot = k_ops + 1
    n_nouns_off = Z_all.shape[0] - k_ops

    Q_ab = None
    if mode == "comm_heuristic_o16":
        Q_ab = real_schur_torus_basis(fit_procrustes_orthogonal(rng.standard_normal((d, d))))
        R_ops = np.stack([
            fit_commuting_signed_orthogonal(np.eye(d) + 0.15 * rng.standard_normal((d, d)), Q_basis=Q_ab, n_sign_axes=4)
            for _ in range(k_tot)
        ])
    elif mode == "block_o4x4":
        R_ops = np.stack([_fit_block_o4x4(np.eye(d) + 0.15 * rng.standard_normal((d, d))) for _ in range(k_tot)])
    else:
        R_ops = np.stack([fit_procrustes_orthogonal(np.eye(d) + 0.15 * rng.standard_normal((d, d))) for _ in range(k_tot)])

    # Convert to unified sequence list: (tok_ids, op_ids, y)
    data: List[Tuple[List[int], List[int], np.ndarray]] = []
    for x, a, y in cal_1_seqs:
        data.append(([x, n_nouns_off + a], [k_ops, a], y))
    for x, a, b, y in cal_seqs:
        data.append(([x, n_nouns_off + a, n_nouns_off + b], [k_ops, a, b], y))

    def _run_seq(toks: List[int], ops: List[int], R_cur: np.ndarray) -> np.ndarray:
        h = np.zeros(d, dtype=np.float64)
        for t_id, op_id in zip(toks, ops):
            h = (h + Z_all[t_id]) @ R_cur[op_id]
        return h

    def _obj(R_cur: np.ndarray) -> float:
        return sum(float(np.dot(_run_seq(toks, ops, R_cur), y)) for toks, ops, y in data)

    cur_obj = _obj(R_ops)
    for _ in range(n_sweeps):
        improved = False
        for k in range(k_tot):
            M_k = np.zeros((d, d), dtype=np.float64)
            for toks, ops, y in data:
                if k not in ops:
                    continue
                L = len(toks)
                u_buf = np.zeros((L, d), dtype=np.float64)
                h = np.zeros(d, dtype=np.float64)
                for t in range(L):
                    u_buf[t] = h + Z_all[toks[t]]
                    h = u_buf[t] @ R_ops[ops[t]]
                bvec = y.copy()
                for t in range(L - 1, -1, -1):
                    if ops[t] == k:
                        M_k += np.outer(u_buf[t], bvec)
                    bvec = bvec @ R_ops[ops[t]].T
            for damp in (0.0, 1.0, 5.0, 20.0):
                M_try = M_k + damp * R_ops[k]
                if mode == "block_o4x4":
                    Rk = _fit_block_o4x4(M_try)
                elif mode == "comm_heuristic_o16":
                    Rk = fit_commuting_signed_orthogonal(M_try, Q_basis=Q_ab, n_sign_axes=4)
                else:
                    Rk = fit_procrustes_orthogonal(M_try)
                R_old = R_ops[k]
                R_ops[k] = Rk
                co = _obj(R_ops)
                if co >= cur_obj - 1e-12:
                    if co > cur_obj + 1e-10:
                        improved = True
                    cur_obj = co
                    break
                R_ops[k] = R_old
        if not improved:
            break
    return R_ops, Q_ab


def eval_part_b1_single_seed(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed) * 1009 + 17)
    d = 16
    k_ops = 6
    n_nouns = 32
    n_cal_nouns = 20

    # Ground-truth operators in SO(4)^4 subset O(16) (exact 24 continuous DOF/op!)
    G_true = np.zeros((k_ops, d, d), dtype=np.float64)
    for k in range(k_ops):
        for b in range(0, d, 4):
            G_true[k, b : b + 4, b : b + 4] = _random_so_k(rng, 4)
    G_noun_true = np.zeros((d, d), dtype=np.float64)
    for b in range(0, d, 4):
        G_noun_true[b : b + 4, b : b + 4] = _random_so_k(rng, 4)

    E_nouns = row_l2_normalize(rng.standard_normal((n_nouns, d)))
    E_ops_tok = row_l2_normalize(rng.standard_normal((k_ops, d)))
    Z_all = np.vstack([E_nouns, E_ops_tok])  # (38, 16)

    all_ord_pairs = [(a, b) for a in range(k_ops) for b in range(k_ops) if a != b]  # 30 ordered pairs
    # Hold out 6 ordered pairs (3 unordered swap pairs) strictly unseen during calibration!
    held_unordered = {(0, 1), (2, 3), (4, 5)}
    cal_ord_pairs = [(a, b) for (a, b) in all_ord_pairs if (min(a, b), max(a, b)) not in held_unordered]  # 24 pairs
    unord_pairs = [(a, b) for a in range(k_ops) for b in range(a + 1, k_ops)]  # 15 unordered pairs
    unord_triples = [(a, b, c) for a in range(k_ops) for b in range(a + 1, k_ops) for c in range(b + 1, k_ops)]  # 20 triples
    perms3 = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]

    sigma = 0.05
    # ---- B1-a Calibration data (nouns 0..19 ONLY, 24/30 pairs + 1-step anchors, ZERO triples!) ----
    cal_1: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for ni in range(n_cal_nouns):
        for a in range(k_ops):
            y = row_l2_normalize(E_nouns[ni] @ G_true[a] + sigma * rng.standard_normal(d))
            cal_1.append((a, E_nouns[ni], y))
    cal_2: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    for ni in range(n_cal_nouns):
        for a, b in cal_ord_pairs:
            y = row_l2_normalize(E_nouns[ni] @ G_true[a] @ G_true[b] + sigma * rng.standard_normal(d))
            cal_2.append((a, b, E_nouns[ni], y))

    # ---- B1-b Calibration data (additive-recurrent [x, A, B] with nonzero Z[A], Z[B], nouns 0..19 ONLY!) ----
    def _true_b1b(ni: int, a: int, b: Optional[int] = None) -> np.ndarray:
        h = (E_nouns[ni] @ G_noun_true + E_ops_tok[a]) @ G_true[a]
        if b is not None:
            h = (h + E_ops_tok[b]) @ G_true[b]
        return h

    cal_b1b_1 = [(ni, a, _true_b1b(ni, a) + sigma * rng.standard_normal(d)) for ni in range(n_cal_nouns) for a in range(k_ops)]
    cal_b1b_2 = [(ni, a, b, _true_b1b(ni, a, b) + sigma * rng.standard_normal(d)) for ni in range(n_cal_nouns) for a, b in cal_ord_pairs]

    # Fit 3 closed-form analytical arms (ZERO backprop, ZERO SGD!)
    R_blk_a, _ = _fit_b1a_alternating_procrustes(cal_1, cal_2, k_ops, d, "block_o4x4", seed)
    R_o16_a, _ = _fit_b1a_alternating_procrustes(cal_1, cal_2, k_ops, d, "full_o16", seed)
    R_ch_a, _ = _fit_b1a_alternating_procrustes(cal_1, cal_2, k_ops, d, "comm_heuristic_o16", seed)

    R_blk_b, _ = _fit_b1b_alternating_procrustes(Z_all, cal_b1b_2, cal_b1b_1, k_ops, d, "block_o4x4", seed)
    R_o16_b, _ = _fit_b1b_alternating_procrustes(Z_all, cal_b1b_2, cal_b1b_1, k_ops, d, "full_o16", seed)
    R_ch_b, _ = _fit_b1b_alternating_procrustes(Z_all, cal_b1b_2, cal_b1b_1, k_ops, d, "comm_heuristic_o16", seed)

    # Basis-invariance check for full_o16 under a random Haar O(16) secret rotation (seed 52001 only to verify!)
    haar_eq_err = 0.0
    if seed == FRESH_SEEDS_B1[0]:
        Q_sec = _random_so_k(rng, d)
        cal_1_rot = [(a, x @ Q_sec, y @ Q_sec) for a, x, y in cal_1]
        cal_2_rot = [(a, b, x @ Q_sec, y @ Q_sec) for a, b, x, y in cal_2]
        R_o16_rot, _ = _fit_b1a_alternating_procrustes(cal_1_rot, cal_2_rot, k_ops, d, "full_o16", seed)
        # Check (Q_sec^T R_o16_rot[k] Q_sec) vs R_o16_a[k] on unseen test states
        diffs_rot = [
            float(np.linalg.norm((E_nouns[20] @ Q_sec) @ R_o16_rot[a] @ R_o16_rot[b] @ Q_sec.T - E_nouns[20] @ R_o16_a[a] @ R_o16_a[b]))
            for a, b in all_ord_pairs
        ]
        haar_eq_err = max(diffs_rot)

    # Fit 2 adversarial omniscient gradient-optimized commuting oracles (CPU PyTorch!)
    # Give them ALL ground-truth 1-step & 2-step targets across ALL 30 pairs AND even test nouns (true omniscient oracle!)
    ora_X1 = np.array([E_nouns[ni] for ni in range(n_nouns) for _ in range(k_ops)], dtype=np.float64)
    ora_a1 = np.array([a for _ in range(n_nouns) for a in range(k_ops)], dtype=np.int64)
    ora_Y1 = np.array([E_nouns[ni] @ G_true[a] for ni in range(n_nouns) for a in range(k_ops)], dtype=np.float64)
    ora_X2 = np.array([E_nouns[ni] for ni in range(n_nouns) for _ in all_ord_pairs], dtype=np.float64)
    ora_a2 = np.array([a for _ in range(n_nouns) for a, _ in all_ord_pairs], dtype=np.int64)
    ora_b2 = np.array([b for _ in range(n_nouns) for _, b in all_ord_pairs], dtype=np.int64)
    ora_Y2 = np.array([E_nouns[ni] @ G_true[a] @ G_true[b] for ni in range(n_nouns) for a, b in all_ord_pairs], dtype=np.float64)
    ora_b1b = [(ni, a, b, _true_b1b(ni, a, b)) for ni in range(n_nouns) for a, b in all_ord_pairs]

    ora_48 = _fit_b1_commuting_gradient_oracle(
        d, 48, 24, 0, k_ops,
        b1a_X1=ora_X1, b1a_a1=ora_a1, b1a_Y1=ora_Y1,
        b1a_X2=ora_X2, b1a_a2=ora_a2, b1a_b2=ora_b2, b1a_Y2=ora_Y2,
        b1b_Z_all=Z_all, b1b_seqs=ora_b1b, seed=seed * 3 + 1,
    )
    ora_56 = _fit_b1_commuting_gradient_oracle(
        d, 56, 24, 8, k_ops,
        b1a_X1=ora_X1, b1a_a1=ora_a1, b1a_Y1=ora_Y1,
        b1a_X2=ora_X2, b1a_a2=ora_a2, b1a_b2=ora_b2, b1a_Y2=ora_Y2,
        b1b_Z_all=Z_all, b1b_seqs=ora_b1b, seed=seed * 3 + 2,
    )

    test_nouns = list(range(n_cal_nouns, n_nouns))  # 12 strictly unseen test nouns

    def _eval_arm(
        R_a: np.ndarray,
        P_in_a: Optional[np.ndarray],
        P_out_a: Optional[np.ndarray],
        R_b: np.ndarray,
        P_in_b: Optional[np.ndarray],
        P_out_b: Optional[np.ndarray],
    ) -> Dict[str, float]:
        def _pred_a2(x: np.ndarray, a: int, b: int) -> np.ndarray:
            if P_in_a is None:
                return x @ R_a[a] @ R_a[b]
            return (x @ P_in_a) @ R_a[a] @ R_a[b] @ P_out_a

        def _pred_a3(x: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
            if P_in_a is None:
                return x @ R_a[a] @ R_a[b] @ R_a[c]
            return (x @ P_in_a) @ R_a[a] @ R_a[b] @ R_a[c] @ P_out_a

        def _pred_a1(x: np.ndarray, a: int) -> np.ndarray:
            if P_in_a is None:
                return x @ R_a[a]
            return (x @ P_in_a) @ R_a[a] @ P_out_a

        def _pred_b(ni: int, a: int, b: int) -> np.ndarray:
            if P_in_b is None:
                h = (E_nouns[ni] @ R_b[k_ops] + E_ops_tok[a]) @ R_b[a]
                return (h + E_ops_tok[b]) @ R_b[b]
            h = ((E_nouns[ni] @ P_in_b) @ R_b[k_ops] + (E_ops_tok[a] @ P_in_b)) @ R_b[a]
            return (h + (E_ops_tok[b] @ P_in_b)) @ R_b[b] @ P_out_b

        # 1-step cosine sanity (proves even commuting oracles genuinely optimize 1-step!)
        cos_1step = np.mean([
            float(np.dot(row_l2_normalize(_pred_a1(E_nouns[ni], a)), E_nouns[ni] @ G_true[a]))
            for ni in test_nouns for a in range(k_ops)
        ])

        # B1-a: 2-step order holonomy (all 15 unordered pairs x 12 unseen nouns = 180) + held-out 3 pairs (36)
        b1a_2x2_all = []
        b1a_2x2_unseen_pairs = []
        max_b1a_diff = 0.0
        for ni in test_nouns:
            x = E_nouns[ni]
            for a, b in unord_pairs:
                p_ab, p_ba = _pred_a2(x, a, b), _pred_a2(x, b, a)
                t_ab, t_ba = x @ G_true[a] @ G_true[b], x @ G_true[b] @ G_true[a]
                dn = float(np.linalg.norm(p_ab - p_ba))
                if dn > max_b1a_diff:
                    max_b1a_diff = dn
                margin = float(np.dot(p_ab - p_ba, t_ab - t_ba))
                sc = 0.5 if abs(margin) <= 1e-12 else (1.0 if margin > 0.0 else 0.0)
                b1a_2x2_all.append(sc)
                if (a, b) in held_unordered:
                    b1a_2x2_unseen_pairs.append(sc)

        # B1-a: 360-way exact target nearest-neighbor retrieval across all (12 unseen nouns x 30 ordered pairs)
        P_360 = np.array([_pred_a2(E_nouns[ni], a, b) for ni in test_nouns for a, b in all_ord_pairs], dtype=np.float64)
        T_360 = np.array([E_nouns[ni] @ G_true[a] @ G_true[b] for ni in test_nouns for a, b in all_ord_pairs], dtype=np.float64)
        S_360 = row_l2_normalize(P_360) @ row_l2_normalize(T_360).T
        # Tie-aware top-1 accuracy (1 / n_tied_max if diagonal is tied for max!)
        top1_360 = []
        for i in range(len(S_360)):
            mx = float(np.max(S_360[i]))
            if S_360[i, i] >= mx - 1e-12:
                n_ties = int(np.sum(S_360[i] >= mx - 1e-12))
                top1_360.append(1.0 / float(n_ties))
            else:
                top1_360.append(0.0)

        # B1-a: Zero-shot 3-step 6-permutation holonomy (20 triples x 12 unseen nouns = 240 sets of 6 perms)
        perm6_accs = []
        for ni in test_nouns:
            x = E_nouns[ni]
            for trip in unord_triples:
                preds = np.array([_pred_a3(x, trip[p[0]], trip[p[1]], trip[p[2]]) for p in perms3], dtype=np.float64)
                tgts = np.array([x @ G_true[trip[p[0]]] @ G_true[trip[p[1]]] @ G_true[trip[p[2]]] for p in perms3], dtype=np.float64)
                # Score each predicted permutation against all 6 true permutations (tie-split exact 1/n_ties)
                S6 = row_l2_normalize(preds) @ row_l2_normalize(tgts).T
                for pi in range(6):
                    mx = float(np.max(S6[pi]))
                    if S6[pi, pi] >= mx - 1e-12:
                        perm6_accs.append(1.0 / float(np.sum(S6[pi] >= mx - 1e-12)))
                    else:
                        perm6_accs.append(0.0)

        # B1-b: Realistic additive-recurrent [x, A, B] vs [x, B, A] (nonzero Z[A], Z[B])
        # (1) Raw order-only 2x2 (exposes the additive-shift loophole!)
        # (2) Noun x Order Binding Interaction 2x2 (mathematically locks ANY commuting family to 50.0%!)
        b1b_raw_2x2 = []
        b1b_inter_2x2 = []
        max_b1b_inter_diff = 0.0
        for a, b in unord_pairs:
            dp_list = []
            dt_list = []
            for ni in test_nouns:
                p_ab, p_ba = _pred_b(ni, a, b), _pred_b(ni, b, a)
                t_ab, t_ba = _true_b1b(ni, a, b), _true_b1b(ni, b, a)
                dp, dt = p_ab - p_ba, t_ab - t_ba
                dp_list.append(dp)
                dt_list.append(dt)
                m_raw = float(np.dot(dp, dt))
                b1b_raw_2x2.append(0.5 if abs(m_raw) <= 1e-12 else (1.0 if m_raw > 0.0 else 0.0))
            for i1 in range(len(test_nouns)):
                for i2 in range(i1 + 1, len(test_nouns)):
                    ddp = dp_list[i1] - dp_list[i2]
                    ddt = dt_list[i1] - dt_list[i2]
                    dn_i = float(np.linalg.norm(ddp))
                    if dn_i > max_b1b_inter_diff:
                        max_b1b_inter_diff = dn_i
                    m_int = float(np.dot(ddp, ddt))
                    b1b_inter_2x2.append(0.5 if abs(m_int) <= 1e-12 else (1.0 if m_int > 0.0 else 0.0))

        return {
            "b1a_1step_cos": float(cos_1step),
            "b1a_2step_order_2x2": float(np.mean(b1a_2x2_all)),
            "b1a_2step_unseen_pairs_2x2": float(np.mean(b1a_2x2_unseen_pairs)),
            "b1a_2step_360way_top1": float(np.mean(top1_360)),
            "b1a_3step_6perm_acc": float(np.mean(perm6_accs)),
            "b1a_max_order_diff": float(max_b1a_diff),
            "b1b_raw_order_2x2": float(np.mean(b1b_raw_2x2)),
            "b1b_interaction_2x2": float(np.mean(b1b_inter_2x2)),
            "b1b_max_interaction_diff": float(max_b1b_inter_diff),
            "max_orth_err_a": float(max_orthogonality_error(R_a)),
            "max_commutator_a": float(max_pairwise_commutator(R_a, k_ops)),
            "max_orth_err_b": float(max_orthogonality_error(R_b)),
            "max_commutator_b": float(max_pairwise_commutator(R_b, k_ops + 1)),
            "min_det_a": float(min(np.linalg.det(R_a[k]) for k in range(k_ops))),
        }

    return {
        "seed": int(seed),
        "haar_equivariance_err_o16": float(haar_eq_err),
        "arms": {
            "nonab_block_O4x4_dof24": _eval_arm(R_blk_a, None, None, R_blk_b, None, None),
            "nonab_procrustes_O16": _eval_arm(R_o16_a, None, None, R_o16_b, None, None),
            "comm_heuristic_O16": _eval_arm(R_ch_a, None, None, R_ch_b, None, None),
            "comm_oracle_grad_O48_dof24": _eval_arm(
                ora_48["R_a"], ora_48["P_in_a"], ora_48["P_out_a"],
                ora_48["R_b"], ora_48["P_in_b"], ora_48["P_out_b"],
            ),
            "comm_oracle_grad_O56_dof32": _eval_arm(
                ora_56["R_a"], ora_56["P_in_a"], ora_56["P_out_a"],
                ora_56["R_b"], ora_56["P_in_b"], ora_56["P_out_b"],
            ),
        },
    }


def run_part_b1() -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n=== PART B1: Algebraic Non-Commutativity Closure (n=20 fresh seeds 52001..52020, CPU) ===", flush=True)
    per_seed = []
    for idx, sd in enumerate(FRESH_SEEDS_B1):
        rec = eval_part_b1_single_seed(sd)
        per_seed.append(rec)
        if (idx + 1) % 5 == 0 or idx == 0:
            a_blk = rec["arms"]["nonab_block_O4x4_dof24"]
            a_o56 = rec["arms"]["comm_oracle_grad_O56_dof32"]
            print(
                f"  [B1 seed {sd}] O(4)^4(24DOF): B1a_2st={a_blk['b1a_2step_order_2x2']*100:5.1f}% "
                f"B1a_6perm={a_blk['b1a_3step_6perm_acc']*100:5.1f}% B1b_int={a_blk['b1b_interaction_2x2']*100:5.1f}% | "
                f"CommOracleO56(32DOF): B1a_2st={a_o56['b1a_2step_order_2x2']*100:5.1f}% "
                f"B1a_6perm={a_o56['b1a_3step_6perm_acc']*100:5.2f}% B1b_raw={a_o56['b1b_raw_order_2x2']*100:5.1f}% "
                f"B1b_int={a_o56['b1b_interaction_2x2']*100:5.1f}%",
                flush=True,
            )

    arm_names = [
        "nonab_block_O4x4_dof24",
        "nonab_procrustes_O16",
        "comm_heuristic_O16",
        "comm_oracle_grad_O48_dof24",
        "comm_oracle_grad_O56_dof32",
    ]
    arm_meta = {
        "nonab_block_O4x4_dof24": {"ambient_dim": 16, "continuous_dof_per_op": 24, "sign_dof_per_op": 4, "solver": "closed_form_procrustes_zero_nn"},
        "nonab_procrustes_O16": {"ambient_dim": 16, "continuous_dof_per_op": 120, "sign_dof_per_op": 1, "solver": "closed_form_procrustes_zero_nn"},
        "comm_heuristic_O16": {"ambient_dim": 16, "continuous_dof_per_op": 6, "sign_dof_per_op": 4, "solver": "closed_form_fixed_schur_basis"},
        "comm_oracle_grad_O48_dof24": {"ambient_dim": 48, "continuous_dof_per_op": 24, "sign_dof_per_op": 0, "solver": "adversarial_omniscient_cpu_adam_oracle"},
        "comm_oracle_grad_O56_dof32": {"ambient_dim": 56, "continuous_dof_per_op": 24, "sign_dof_per_op": 8, "solver": "adversarial_omniscient_cpu_adam_oracle"},
    }
    metrics = [
        "b1a_1step_cos", "b1a_2step_order_2x2", "b1a_2step_unseen_pairs_2x2",
        "b1a_2step_360way_top1", "b1a_3step_6perm_acc",
        "b1b_raw_order_2x2", "b1b_interaction_2x2",
    ]
    summary: Dict[str, Any] = {}
    for an in arm_names:
        summary[an] = dict(arm_meta[an])
        for m in metrics:
            vals = np.array([r["arms"][an][m] for r in per_seed], dtype=np.float64)
            summary[an][m] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals, ddof=1)), 6),
                "min": round(float(np.min(vals)), 6),
                "max": round(float(np.max(vals)), 6),
            }
        summary[an]["max_b1a_order_diff_all20"] = float(f"{max(r['arms'][an]['b1a_max_order_diff'] for r in per_seed):.3e}")
        summary[an]["max_b1b_interaction_diff_all20"] = float(f"{max(r['arms'][an]['b1b_max_interaction_diff'] for r in per_seed):.3e}")
        summary[an]["max_orth_err_a_all20"] = float(f"{max(r['arms'][an]['max_orth_err_a'] for r in per_seed):.3e}")
        summary[an]["max_commutator_a_all20"] = float(f"{max(r['arms'][an]['max_commutator_a'] for r in per_seed):.3e}")
        summary[an]["max_orth_err_b_all20"] = float(f"{max(r['arms'][an]['max_orth_err_b'] for r in per_seed):.3e}")
        summary[an]["max_commutator_b_all20"] = float(f"{max(r['arms'][an]['max_commutator_b'] for r in per_seed):.3e}")
        summary[an]["n_seeds_det_minus1_a"] = int(sum(1 for r in per_seed if r["arms"][an]["min_det_a"] < 0.0))

    contrast_specs = [
        ("b1a_2step_O4x4_vs_comm_O56", "nonab_block_O4x4_dof24", "comm_oracle_grad_O56_dof32", "b1a_2step_order_2x2"),
        ("b1a_2step_O16_vs_comm_O56", "nonab_procrustes_O16", "comm_oracle_grad_O56_dof32", "b1a_2step_order_2x2"),
        ("b1a_6perm_O4x4_vs_comm_O56", "nonab_block_O4x4_dof24", "comm_oracle_grad_O56_dof32", "b1a_3step_6perm_acc"),
        ("b1a_6perm_O16_vs_comm_O56", "nonab_procrustes_O16", "comm_oracle_grad_O56_dof32", "b1a_3step_6perm_acc"),
        ("b1b_inter_O4x4_vs_comm_O56", "nonab_block_O4x4_dof24", "comm_oracle_grad_O56_dof32", "b1b_interaction_2x2"),
        ("b1b_inter_O16_vs_comm_O56", "nonab_procrustes_O16", "comm_oracle_grad_O56_dof32", "b1b_interaction_2x2"),
    ]
    raw_ps = []
    contrasts: Dict[str, Any] = {}
    for cid, a_arm, b_arm, m in contrast_specs:
        va = np.array([r["arms"][a_arm][m] for r in per_seed], dtype=np.float64)
        vb = np.array([r["arms"][b_arm][m] for r in per_seed], dtype=np.float64)
        diff = va - vb
        p2s = exact_wilcoxon_signed_rank_two_sided(diff)
        raw_ps.append(p2s)
        contrasts[cid] = {
            "mean_a": round(float(np.mean(va)), 6),
            "mean_b": round(float(np.mean(vb)), 6),
            "delta_mean": round(float(np.mean(diff)), 6),
            "wins": int(np.sum(diff > 1e-12)),
            "ties": int(np.sum(np.abs(diff) <= 1e-12)),
            "losses": int(np.sum(diff < -1e-12)),
            "p_wilcoxon_exact_2s": float(f"{p2s:.3e}"),
        }
    for (cid, _, _, _), ph in zip(contrast_specs, holm_adjust(raw_ps)):
        contrasts[cid]["p_holm6"] = float(f"{ph:.3e}")

    print("\n--- Part B1 Summary (20 Fresh Seeds 52001..52020) ---", flush=True)
    for an in arm_names:
        s = summary[an]
        print(
            f"  [{an:<27}] 1st_cos={s['b1a_1step_cos']['mean']:.3f} | "
            f"B1a 2st={s['b1a_2step_order_2x2']['mean']*100:5.2f}% (unseen={s['b1a_2step_unseen_pairs_2x2']['mean']*100:5.2f}%) "
            f"360way={s['b1a_2step_360way_top1']['mean']*100:5.2f}% 6perm={s['b1a_3step_6perm_acc']['mean']*100:5.2f}% | "
            f"B1b raw={s['b1b_raw_order_2x2']['mean']*100:5.2f}% inter={s['b1b_interaction_2x2']['mean']*100:5.2f}% | "
            f"max_comm={s['max_commutator_a_all20']:.1e}",
            flush=True,
        )

    return {
        "n_seeds": len(FRESH_SEEDS_B1),
        "seeds": FRESH_SEEDS_B1,
        "haar_equivariance_err_o16_seed52001": float(f"{per_seed[0]['haar_equivariance_err_o16']:.3e}"),
        "summary": summary,
        "paired_contrasts_holm6": contrasts,
        "per_seed": per_seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# PART B2: Real-English Fiber-Bundle + Unsupervised NPD Clause Folding (i & ii)
# =============================================================================

@torch.no_grad()
def extract_llm_sentence_embeddings_cpu(
    groups: Dict[str, List[str]],
    model_path: Path,
    layer_indices: List[int],
    batch_size: int = 32,
    norm_diag_group: str = "test",
) -> Tuple[Dict[str, Dict[int, np.ndarray]], Dict[int, Dict[str, float]]]:
    """Strictly CPU-only frozen LLM hidden-state extractor (padding_side='right', per-token spherical norm)."""
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(str(model_path), local_files_only=True, dtype=torch.float32).to(CPU_DEVICE)
    model.eval()

    out_all: Dict[str, Dict[int, np.ndarray]] = {}
    tok0_norms: Dict[int, List[float]] = {li: [] for li in layer_indices}
    rest_norms: Dict[int, List[float]] = {li: [] for li in layer_indices}

    for gname, sentences in groups.items():
        bufs: Dict[int, List[np.ndarray]] = {li: [] for li in layer_indices}
        for b0 in range(0, len(sentences), batch_size):
            batch = sentences[b0 : b0 + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=64)
            input_ids = enc["input_ids"].to(CPU_DEVICE)
            attn_mask = enc["attention_mask"].to(CPU_DEVICE)
            out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
            hs = out.hidden_states
            mask_f = attn_mask.unsqueeze(-1).float()
            denom = mask_f.sum(dim=1).clamp_min(1.0)
            for li in layer_indices:
                h_f = hs[li].float()
                norms = torch.linalg.norm(h_f, dim=-1, keepdim=True)
                if gname == norm_diag_group:
                    n2d = norms.squeeze(-1).numpy()
                    m2d = attn_mask.numpy().astype(bool)
                    tok0_norms[li].extend(n2d[:, 0].tolist())
                    if n2d.shape[1] > 1:
                        rv = n2d[:, 1:][m2d[:, 1:]]
                        if rv.size > 0:
                            rest_norms[li].append(float(np.mean(rv)))
                h_u = h_f / norms.clamp_min(1e-8)
                pooled = (h_u * mask_f).sum(dim=1) / denom
                bufs[li].append(pooled.numpy().astype(np.float64))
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
    return out_all, norm_diag


def _npd_bridge_gain(ids: List[int], i: int, j: int, U: np.ndarray, W: np.ndarray) -> float:
    """Unsupervised CC_dirJW_p0.5 net coherence bridge gain across excised span [i..j]."""
    e_gain = float(np.dot(U[ids[i - 1]], W[ids[j + 1]]))
    e_cut = 0.5 * (float(np.dot(U[ids[i - 1]], W[ids[i]])) + float(np.dot(U[ids[j]], W[ids[j + 1]])))
    return e_gain - e_cut


def peel_real_english_npd(
    ids: List[int],
    U: np.ndarray,
    W: np.ndarray,
    *,
    rel_token_ids: Optional[set[int]] = None,
    tau_gain: float = -0.10,
    min_len: int = 3,
    max_len: int = 6,
    max_depth: int = 2,
) -> Dict[str, Any]:
    """
    Unsupervised NPD relative-clause span peeling on real English using ONLY CC_dirJW_p0.5 (U_out . W_in):
      - If `rel_token_ids` is provided (`npd_rel_bridge`), anchors span start `i` at rightmost
        relativizer token in {that, who, which, whom} and chooses closing boundary `j` unsupervised
        by maximizing net bond gain Delta E_NPD(i, j).
      - If `rel_token_ids is None` (`npd_pure_bridge`), searches ALL candidate spans (i, j) of
        length [min_len..max_len] and peels the maximum-gain span exceeding `tau_gain`.
    Returns outer skeleton, attachment sites with composed span token chains, and peeled inner clauses.
    """
    cur = list(ids)
    # Track original token index of each element in cur for exact boundary evaluation
    orig_pos = list(range(len(ids)))
    # Track peeled spans attached immediately after each surviving skeleton token
    attached_spans: List[List[List[int]]] = [[] for _ in range(len(cur))]
    clauses: List[Dict[str, Any]] = []

    for _lvl in range(max_depth):
        L = len(cur)
        if L < min_len + 2:
            break
        best_span = None
        best_gain = -1e9

        if rel_token_ids is not None:
            op_positions = [idx for idx in range(1, L - 1) if cur[idx] in rel_token_ids]
            if not op_positions:
                break
            i = op_positions[-1]  # rightmost = innermost!
            for j in range(i + min_len - 1, min(L - 1, i + max_len)):
                if cur[j + 1] in rel_token_ids:
                    continue
                g = _npd_bridge_gain(cur, i, j, U, W)
                if g > best_gain:
                    best_gain = g
                    best_span = (i, j)
        else:
            for i in range(1, L - min_len):
                for j in range(i + min_len - 1, min(L - 1, i + max_len)):
                    g = _npd_bridge_gain(cur, i, j, U, W)
                    if g > best_gain:
                        best_gain = g
                        best_span = (i, j)

        if best_span is None or best_gain < tau_gain:
            break
        i, j = best_span
        span_toks = list(cur[i : j + 1])
        # Collect full token sequence of any nested child spans already peeled inside [i..j]
        full_span_toks: List[int] = []
        for p in range(i, j + 1):
            full_span_toks.append(cur[p])
            for ch in attached_spans[p]:
                full_span_toks.extend(ch)

        clauses.append({
            "head_tok": int(cur[i - 1]),
            "head_orig_pos": int(orig_pos[i - 1]),
            "span_toks": span_toks,
            "full_span_toks": full_span_toks,
            "orig_start": int(orig_pos[i]),
            "orig_end": int(orig_pos[j]),
            "bridge_gain": float(best_gain),
        })
        attached_spans[i - 1].append(full_span_toks)
        del cur[i : j + 1]
        del orig_pos[i : j + 1]
        del attached_spans[i : j + 1]

    return {
        "skeleton": cur,
        "attached_spans": attached_spans,
        "clauses": clauses,
        "depth": len(clauses),
    }


def _fiber_residual(G: np.ndarray, B: np.ndarray) -> np.ndarray:
    """High-pass orthogonal isometric syntax residual F = norm(G - <G, B> B), exact F perp B."""
    proj = float(np.dot(G, B))
    res = G - proj * B
    n = float(np.linalg.norm(res))
    if n <= 1e-12:
        return np.zeros_like(G)
    return res / n


def _compose_npd_folded_sentence(
    ids: List[int],
    U: np.ndarray,
    W: np.ndarray,
    Z: np.ndarray,
    slot_map: np.ndarray,
    R_uu: np.ndarray,
    R_ww: np.ndarray,
    *,
    alpha_gauge: float,
    lam_fiber: float,
    rel_token_ids: Optional[set[int]],
    tau_gain: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Real-English NPD Clause-Folded Fiber-Bundle Section on S^{767}:
      1. Peel embedded spans via unsupervised CC_dirJW_p0.5 bond-energy NPD.
      2. Compute exact composed orthogonal R_super = prod R_w in O(128) across each peeled span
         and APPLY R_super during outer skeleton bidirectional transport.
      3. Retain inner clause states z_super = transport([head_tok] + span_toks).
      4. Form unit-norm direct sum [sqrt(1-lam) B || sqrt(lam/2) F_outer || sqrt(lam/2) F_inner]
         (reducing smoothly to [sqrt(1-lam) B || sqrt(lam) F_outer || 0] when depth == 0).
    """
    d = U.shape[1]
    B = embed_sentence_coherence_capital(ids, Z, mode="mean")
    peel = peel_real_english_npd(ids, U, W, rel_token_ids=rel_token_ids, tau_gain=tau_gain)
    skel = peel["skeleton"]
    att = peel["attached_spans"]
    L = len(skel)
    a = float(alpha_gauge)
    one_m_a = 1.0 - a
    max_rsup_orth_err = 0.0

    # Precompute R_super_fwd and R_super_bwd at each skeleton attachment position
    rsup_fwd: Dict[int, np.ndarray] = {}
    rsup_bwd: Dict[int, np.ndarray] = {}
    for pos, span_list in enumerate(att):
        if not span_list:
            continue
        Rf = np.eye(d, dtype=np.float64)
        Rb = np.eye(d, dtype=np.float64)
        for sp_toks in span_list:
            for w in sp_toks:
                Rf = Rf @ R_uu[int(slot_map[w])].astype(np.float64, copy=False)
            for w in reversed(sp_toks):
                Rb = Rb @ R_ww[int(slot_map[w])].astype(np.float64, copy=False)
        err_f = max_orthogonality_error(Rf)
        err_b = max_orthogonality_error(Rb)
        max_rsup_orth_err = max(max_rsup_orth_err, err_f, err_b)
        rsup_fwd[pos] = Rf
        rsup_bwd[pos] = Rb

    # Outer skeleton forward transport APPLYING R_super at peeled attachment sites
    H_f = np.empty((L, d), dtype=np.float64)
    h = np.zeros(d, dtype=np.float64)
    for t in range(L):
        wid = int(skel[t])
        u_t = U[wid]
        if t == 0:
            h = u_t.copy()
        else:
            rot = h @ R_uu[int(slot_map[wid])].astype(np.float64, copy=False)
            cand = one_m_a * u_t + a * rot
            n = float(np.linalg.norm(cand))
            h = cand / n if n > 1e-12 else u_t.copy()
        if t in rsup_fwd:
            h = h @ rsup_fwd[t]
        H_f[t] = h

    # Outer skeleton backward transport APPLYING R_super_bwd at peeled attachment sites
    H_b = np.empty((L, d), dtype=np.float64)
    hb = np.zeros(d, dtype=np.float64)
    for t in range(L - 1, -1, -1):
        wid = int(skel[t])
        w_t = W[wid]
        if t == L - 1:
            hb = w_t.copy()
        else:
            if t in rsup_bwd:
                hb = hb @ rsup_bwd[t]
            rot_b = hb @ R_ww[int(slot_map[wid])].astype(np.float64, copy=False)
            cand_b = one_m_a * w_t + a * rot_b
            nb = float(np.linalg.norm(cand_b))
            hb = cand_b / nb if nb > 1e-12 else w_t.copy()
        H_b[t] = hb

    vf = row_l2_normalize(np.mean(H_f, axis=0))
    vb = row_l2_normalize(np.mean(H_b, axis=0))
    G_outer = row_l2_normalize(np.concatenate([vf, vb], axis=0))
    F_outer = _fiber_residual(G_outer, B)

    if peel["depth"] > 0:
        z_inners = [
            transport_sentence_bidirectional_gauge(
                [cl["head_tok"]] + cl["span_toks"], U, W, slot_map, R_uu, R_ww, alpha_gauge=alpha_gauge, pool="mean"
            )
            for cl in peel["clauses"]
        ]
        G_inner = row_l2_normalize(np.mean(np.vstack(z_inners), axis=0))
        F_inner = _fiber_residual(G_inner, B)
        vec = np.concatenate([
            math.sqrt(1.0 - lam_fiber) * B,
            math.sqrt(0.5 * lam_fiber) * F_outer,
            math.sqrt(0.5 * lam_fiber) * F_inner,
        ])
    else:
        vec = np.concatenate([
            math.sqrt(1.0 - lam_fiber) * B,
            math.sqrt(lam_fiber) * F_outer,
            np.zeros(2 * d, dtype=np.float64),
        ])

    return row_l2_normalize(vec), {"depth": peel["depth"], "clauses": peel["clauses"], "max_rsup_orth_err": max_rsup_orth_err}


def run_part_b2_intrinsic_role_binding(
    gpt2_tok: Any,
    U64: np.ndarray,
    W64: np.ndarray,
    Z64: np.ndarray,
    slot_map: np.ndarray,
    bank_uu: Dict[str, Any],
    bank_ww: Dict[str, Any],
    alpha_sent: float,
    lam_star: float,
    rel_tok_ids: set[int],
    tau_pure: float,
    nested_pairs_60: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Part B2-(ii): Intrinsic Zero-LLM Role-Binding Readout on Frozen 50K CC_dirJW_p0.5 Sphere.
    Strictly noun- and verb-disjoint splits (40 cal nouns & 16 cal verbs vs 40 unseen test nouns & 16 unseen test verbs).
      - Tier 1: Frozen unsupervised WikiText-103 trigram composers + closed-form Tikhonov readout.
      - Tier 2: Real-English 50K-atlas clause-calibrated orthogonal gauge + unsupervised NPD folding.
    """
    t0 = time.perf_counter()
    print("\n=== PART B2-(ii): Intrinsic Zero-LLM Role-Binding Readout (50K CC_dirJW_p0.5, Unseen Nouns & Verbs) ===", flush=True)
    splits = build_b2_intrinsic_role_splits(seed=52101)
    cal_d0, cal_d1 = splits["cal_d0"], splits["cal_d1"]
    test_d1, test_d2 = splits["test_d1"], splits["test_d2"]

    noun_to_id = {w: gpt2_tok.encode(" " + w, add_special_tokens=False)[0] for w in list(CAL_NOUNS_40) + list(TEST_NOUNS_40)}
    test_noun_list = list(TEST_NOUNS_40)
    test_noun_ids = np.array([noun_to_id[w] for w in test_noun_list], dtype=np.int64)
    test_noun_idx = {w: i for i, w in enumerate(test_noun_list)}

    # ---- TIER 1: Frozen Unsupervised WikiText-103 Trigram Representations + Closed-Form Readout ----
    def _embed_b2_tier1(texts: List[str], comp: str) -> np.ndarray:
        ids_list = [gpt2_tok.encode(s, add_special_tokens=False) for s in texts]
        out = []
        for ids in ids_list:
            if comp == "cc_mean":
                out.append(embed_sentence_coherence_capital(ids, Z64, mode="mean"))
            elif comp == "cc_identity_recurrent":
                out.append(transport_sentence_bidirectional_gauge(ids, U64, W64, None, None, None, alpha_gauge=alpha_sent, pool="mean", identity_mode=True))
            elif comp == "cc_abelian_gauge":
                out.append(transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_ab"], bank_ww["R_ab"], alpha_gauge=alpha_sent, pool="mean"))
            elif comp == "cc_procrustes_gauge":
                out.append(transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], alpha_gauge=alpha_sent, pool="mean"))
            elif comp == "cc_fiber_bundle_base_plus_gauge":
                B = embed_sentence_coherence_capital(ids, Z64, mode="mean")
                G = transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], alpha_gauge=alpha_sent, pool="mean")
                F = _fiber_residual(G, B)
                out.append(row_l2_normalize(np.concatenate([math.sqrt(1.0 - lam_star) * B, math.sqrt(lam_star) * F])))
            elif comp == "cc_fiber_bundle_base_plus_identity":
                B = embed_sentence_coherence_capital(ids, Z64, mode="mean")
                G = transport_sentence_bidirectional_gauge(ids, U64, W64, None, None, None, alpha_gauge=alpha_sent, pool="mean", identity_mode=True)
                F = _fiber_residual(G, B)
                out.append(row_l2_normalize(np.concatenate([math.sqrt(1.0 - lam_star) * B, math.sqrt(lam_star) * F])))
            elif comp == "cc_npd_rel_bridge_folded":
                v, _ = _compose_npd_folded_sentence(
                    ids, U64, W64, Z64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"],
                    alpha_gauge=alpha_sent, lam_fiber=lam_star, rel_token_ids=rel_tok_ids, tau_gain=-0.10,
                )
                out.append(v)
            else:
                raise ValueError(comp)
        return np.vstack(out)

    cal_d1_txts = [ex["text"] for ex in cal_d1]
    te_d1_txts = [ex["text"] for ex in test_d1]
    Y_cal_ms = np.vstack([Z64[noun_to_id[ex["matrix_subj"]]] for ex in cal_d1])
    Y_cal_es = np.vstack([Z64[noun_to_id[ex["emb_subj"]]] for ex in cal_d1])
    Z_test_codebook = row_l2_normalize(Z64[test_noun_ids])  # (40, 256)

    def _fit_closed_form_ridge_cv(X_tr: np.ndarray, Y_tr: np.ndarray) -> Tuple[np.ndarray, float]:
        """5-fold CV strictly inside calibration split over {0.1, 1.0, 10.0, 50.0}; closed-form solve."""
        n, df = X_tr.shape
        best_lam, best_cos = 1.0, -1e9
        for lam in (0.1, 1.0, 10.0, 50.0):
            eye = lam * np.eye(df, dtype=np.float64)
            cs = []
            for f in range(5):
                m_val = np.arange(n) % 5 == f
                X_a, Y_a = X_tr[~m_val], Y_tr[~m_val]
                X_b, Y_b = X_tr[m_val], Y_tr[m_val]
                W = np.linalg.solve(X_a.T @ X_a + eye, X_a.T @ Y_a)
                P = row_l2_normalize(X_b @ W)
                cs.append(float(np.mean(np.sum(P * row_l2_normalize(Y_b), axis=1))))
            mc = float(np.mean(cs))
            if mc > best_cos:
                best_cos = mc
                best_lam = lam
        W_full = np.linalg.solve(X_tr.T @ X_tr + best_lam * np.eye(df, dtype=np.float64), X_tr.T @ Y_tr)
        return W_full, best_lam

    tier1_composers = [
        "cc_mean", "cc_identity_recurrent", "cc_abelian_gauge", "cc_procrustes_gauge",
        "cc_fiber_bundle_base_plus_gauge", "cc_fiber_bundle_base_plus_identity", "cc_npd_rel_bridge_folded",
    ]
    tier1_res: Dict[str, Any] = {}
    for comp in tier1_composers:
        X_cal = _embed_b2_tier1(cal_d1_txts, comp)
        X_te = _embed_b2_tier1(te_d1_txts, comp)
        W_ms, lam_ms = _fit_closed_form_ridge_cv(X_cal, Y_cal_ms)
        W_es, lam_es = _fit_closed_form_ridge_cv(X_cal, Y_cal_es)
        P_ms = row_l2_normalize(X_te @ W_ms)
        P_es = row_l2_normalize(X_te @ W_es)

        ms_cand, es_cand, joint_cand = [], [], []
        ms_40, es_40 = [], []
        for i, ex in enumerate(test_d1):
            cands_3 = [ex["matrix_subj"], ex["emb_obj"] if not ex["is_orc"] else ex["emb_subj"], ex["matrix_obj"]]
            # Unique in-sentence nouns: N1=matrix_subj, N2=other embedded noun, N3=matrix_obj
            n1 = ex["matrix_subj"]
            n2 = ex["emb_obj"] if ex["emb_subj"] == n1 else ex["emb_subj"]
            n3 = ex["matrix_obj"]
            s_ms_3 = [float(np.dot(P_ms[i], Z64[noun_to_id[w]])) for w in (n1, n2, n3)]
            s_es_2 = [float(np.dot(P_es[i], Z64[noun_to_id[w]])) for w in (n1, n2)]
            ok_ms = 1.0 if s_ms_3[0] > max(s_ms_3[1], s_ms_3[2]) + 1e-12 else (0.5 if abs(s_ms_3[0] - max(s_ms_3)) <= 1e-12 else 0.0)
            true_es_idx = 0 if ex["emb_subj"] == n1 else 1
            other_es_idx = 1 - true_es_idx
            ok_es = 1.0 if s_es_2[true_es_idx] > s_es_2[other_es_idx] + 1e-12 else (0.5 if abs(s_es_2[0] - s_es_2[1]) <= 1e-12 else 0.0)
            ms_cand.append(ok_ms)
            es_cand.append(ok_es)
            joint_cand.append(1.0 if (ok_ms == 1.0 and ok_es == 1.0) else 0.0)
            ms_40.append(1.0 if int(np.argmax(Z_test_codebook @ P_ms[i])) == test_noun_idx[ex["matrix_subj"]] else 0.0)
            es_40.append(1.0 if int(np.argmax(Z_test_codebook @ P_es[i])) == test_noun_idx[ex["emb_subj"]] else 0.0)

        tier1_res[comp] = {
            "cv_lam_mat_subj": lam_ms,
            "cv_lam_emb_subj": lam_es,
            "mat_subj_in_sent_3way": round(float(np.mean(ms_cand)), 6),
            "emb_subj_in_sent_2way": round(float(np.mean(es_cand)), 6),
            "joint_in_sent_acc": round(float(np.mean(joint_cand)), 6),
            "mat_subj_40way_top1": round(float(np.mean(ms_40)), 6),
            "emb_subj_40way_top1": round(float(np.mean(es_40)), 6),
        }
        print(
            f"  [B2ii Tier1 {comp:<34}] InSent MatSubj(3w)={np.mean(ms_cand)*100:5.1f}% "
            f"EmbSubj(2w)={np.mean(es_cand)*100:5.1f}% Joint={np.mean(joint_cand)*100:5.1f}% | "
            f"40way Mat={np.mean(ms_40)*100:5.1f}% Emb={np.mean(es_40)*100:5.1f}%",
            flush=True,
        )

    # ---- TIER 2: Real-English 50K CC_dirJW_p0.5 Clause-Calibrated Orthogonal Gauge + Unsupervised NPD ----
    # Project frozen 50,257-token CC_dirJW_p0.5 Z_concat onto top d_e=12 unsupervised SVD subspace (ZERO labels!)
    # D = 64 = 4 x 12D active role slots [MatSubj, MatObj, EmbSubj, EmbObj] + 16D orthogonal complement sink!
    active_mask = (np.linalg.norm(U64, axis=1) > 0.5) & (np.linalg.norm(W64, axis=1) > 0.5)
    Z_act = Z64[active_mask]
    Z_mu = np.mean(Z_act, axis=0, keepdims=True)
    _, _, Vt_vocab = np.linalg.svd(Z_act - Z_mu, full_matrices=False)
    d_e = 12
    D = 64
    E_real_50k = row_l2_normalize((Z64 - Z_mu) @ Vt_vocab[:d_e].T)  # (50257, 12) frozen real English geometry!

    rng_t2 = np.random.default_rng(52201)
    Q_role = fit_procrustes_orthogonal(rng_t2.standard_normal((D, D)))
    P_slot = [Q_role[k * d_e : (k + 1) * d_e, :] for k in range(4)]  # 0:MatSubj, 1:MatObj, 2:EmbSubj, 3:EmbObj
    Q_in = fit_procrustes_orthogonal(rng_t2.standard_normal((D, D)))
    P_in = Q_in[:d_e, :]

    # Unsupervised spherical clustering of calibration vocabulary ONLY (zero test nouns, zero test verbs, zero POS labels!)
    cal_tok_ids_set = set()
    for ex in cal_d0 + cal_d1:
        cal_tok_ids_set.update(gpt2_tok.encode(ex["text"], add_special_tokens=False))
    cal_tok_ids = sorted(cal_tok_ids_set)
    # 6 natural syntactic classes in the clause grammar: {Nouns, Verbs, "The", " the", " that", "."}
    cal_assign, cl_centers = _unsupervised_spherical_clusters(Z64[cal_tok_ids], n_clusters=6)
    n_ops_t2 = 6

    def _tok_cluster(tid: int) -> int:
        return int(np.argmax(cl_centers @ Z64[tid]))

    # Measure unsupervised cluster purity on calibration words AND zero-shot on unseen test nouns & verbs!
    cal_noun_id_set = {gpt2_tok.encode(" " + w, add_special_tokens=False)[0] for w in CAL_NOUNS_40}
    cal_verb_id_set = {gpt2_tok.encode(" " + w, add_special_tokens=False)[0] for w in CAL_VERBS_16}
    te_noun_id_set = {gpt2_tok.encode(" " + w, add_special_tokens=False)[0] for w in TEST_NOUNS_40}
    te_verb_id_set = {gpt2_tok.encode(" " + w, add_special_tokens=False)[0] for w in TEST_VERBS_16}

    cal_true_cls = []
    for tid in cal_tok_ids:
        if tid in cal_noun_id_set:
            cal_true_cls.append(0)
        elif tid in cal_verb_id_set:
            cal_true_cls.append(1)
        else:
            cal_true_cls.append(2 + (tid % 4))
    cal_purity = sum(
        int(Counter([cal_true_cls[i] for i in range(len(cal_tok_ids)) if cal_assign[i] == c]).most_common(1)[0][1])
        for c in range(n_ops_t2)
        if np.any(cal_assign == c)
    ) / float(len(cal_tok_ids))
    # Dominant noun cluster & verb cluster discovered unsupervised on calibration
    dom_noun_cl = Counter([_tok_cluster(t) for t in cal_noun_id_set]).most_common(1)[0][0]
    dom_verb_cl = Counter([_tok_cluster(t) for t in cal_verb_id_set]).most_common(1)[0][0]
    zs_test_noun_cl_acc = float(np.mean([_tok_cluster(t) == dom_noun_cl for t in te_noun_id_set]))
    zs_test_verb_cl_acc = float(np.mean([_tok_cluster(t) == dom_verb_cl for t in te_verb_id_set]))
    print(
        f"  [B2ii Tier2 Unsup Clustering] cal_purity={cal_purity*100:.1f}% | "
        f"zero-shot unseen test noun->noun_cl={zs_test_noun_cl_acc*100:.1f}%, verb->verb_cl={zs_test_verb_cl_acc*100:.1f}%",
        flush=True,
    )

    def _z_vec(tid: int) -> np.ndarray:
        return E_real_50k[tid] @ P_in

    def _run_t2_seq(toks: List[int], ops: List[int], R_ops: np.ndarray) -> np.ndarray:
        h = np.zeros(D, dtype=np.float64)
        for tid, op in zip(toks, ops):
            h = (h + _z_vec(tid)) @ R_ops[op]
        return h

    def _fit_t2_gs(
        dataset: List[Tuple[List[int], List[int], np.ndarray]],
        n_ops: int,
        *,
        abelian: bool = False,
        Q_ab: Optional[np.ndarray] = None,
        n_sweeps: int = 26,
        seed_gs: int = 1,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        rg = np.random.default_rng(seed_gs)
        if abelian:
            if Q_ab is None:
                Q_ab = real_schur_torus_basis(fit_procrustes_orthogonal(rg.standard_normal((D, D))))
            R_ops = np.stack([
                fit_commuting_signed_orthogonal(np.eye(D) + 0.2 * rg.standard_normal((D, D)), Q_basis=Q_ab, n_sign_axes=8)
                for _ in range(n_ops)
            ])
        else:
            R_ops = np.stack([fit_procrustes_orthogonal(np.eye(D) + 0.2 * rg.standard_normal((D, D))) for _ in range(n_ops)])

        def _obj(Rc: np.ndarray) -> float:
            return sum(float(np.dot(_run_t2_seq(tk, op, Rc), y)) for tk, op, y in dataset) / float(max(len(dataset), 1))

        cur_o = _obj(R_ops)
        nf = float(max(len(dataset), 1))
        for _ in range(n_sweeps):
            for k in range(n_ops):
                M_k = np.zeros((D, D), dtype=np.float64)
                hit = False
                for tk, op, y in dataset:
                    if k not in op:
                        continue
                    hit = True
                    L = len(tk)
                    ub = np.zeros((L, D), dtype=np.float64)
                    h = np.zeros(D, dtype=np.float64)
                    for t in range(L):
                        ub[t] = h + _z_vec(tk[t])
                        h = ub[t] @ R_ops[op[t]]
                    bv = y.copy()
                    for t in range(L - 1, -1, -1):
                        if op[t] == k:
                            M_k += np.outer(ub[t], bv)
                        bv = bv @ R_ops[op[t]].T
                if not hit or float(np.linalg.norm(M_k, ord="fro")) < 1e-12:
                    continue
                for damp in (0.0, 0.25, 1.0, 4.0, 16.0):
                    M_try = M_k + (damp * nf) * R_ops[k]
                    Rk = fit_commuting_signed_orthogonal(M_try, Q_basis=Q_ab, n_sign_axes=8) if abelian else fit_procrustes_orthogonal(M_try)
                    R_old = R_ops[k]
                    R_ops[k] = Rk
                    co = _obj(R_ops)
                    if co >= cur_o - 1e-12:
                        cur_o = co
                        break
                    R_ops[k] = R_old
        return R_ops, Q_ab

    # Build calibration targets strictly on calibration nouns/verbs
    d0_data = []
    for ex in cal_d0:
        tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
        ops = [_tok_cluster(t) for t in tks]
        y = (E_real_50k[noun_to_id[ex["matrix_subj"]]] @ P_slot[0] + E_real_50k[noun_to_id[ex["matrix_obj"]]] @ P_slot[1]) / math.sqrt(2.0)
        d0_data.append((tks, ops, y))

    # Peel cal_d1 strictly via unsupervised CC_dirJW_p0.5 bridge-drop NPD!
    inner_data = []
    d1_flat_data = []
    cal_d1_exact_peel = 0
    for ex in cal_d1:
        tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
        ops = [_tok_cluster(t) for t in tks]
        y_out = (E_real_50k[noun_to_id[ex["matrix_subj"]]] @ P_slot[0] + E_real_50k[noun_to_id[ex["matrix_obj"]]] @ P_slot[1]) / math.sqrt(2.0)
        y_in = (E_real_50k[noun_to_id[ex["emb_subj"]]] @ P_slot[2] + E_real_50k[noun_to_id[ex["emb_obj"]]] @ P_slot[3]) / math.sqrt(2.0)
        d1_flat_data.append((tks, ops, (y_out + y_in) / math.sqrt(2.0)))
        peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rel_tok_ids, tau_gain=-0.10)
        if peel["depth"] == 1:
            cl = peel["clauses"][0]
            if cl["orig_start"] == 2 and cl["orig_end"] == 5:
                cal_d1_exact_peel += 1
            in_tks = [cl["head_tok"]] + cl["span_toks"]
            inner_data.append((in_tks, [_tok_cluster(t) for t in in_tks], y_in))

    R_t2_out, _ = _fit_t2_gs(d0_data, n_ops_t2, abelian=False, n_sweeps=28, seed_gs=52211)
    R_t2_in, _ = _fit_t2_gs(inner_data, n_ops_t2, abelian=False, n_sweeps=28, seed_gs=52212)

    # Fit locked clause modifier R_locked in O(64) on peeled cal_d1 (mirrors Pillar 1!)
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
        h_b = _run_t2_seq(skel[: site + 1], sk_ops[: site + 1], R_t2_out)
        R_tail = np.eye(D, dtype=np.float64)
        z_tail = np.zeros(D, dtype=np.float64)
        for t in range(site + 1, len(skel)):
            Rt = R_t2_out[sk_ops[t]]
            R_tail = R_tail @ Rt
            z_tail = (z_tail + _z_vec(skel[t])) @ Rt
        y_out = (E_real_50k[noun_to_id[ex["matrix_subj"]]] @ P_slot[0] + E_real_50k[noun_to_id[ex["matrix_obj"]]] @ P_slot[1]) / math.sqrt(2.0)
        Hb_l.append(h_b)
        Hn_l.append((y_out - z_tail) @ R_tail.T)
    R_t2_locked = fit_procrustes_orthogonal(np.asarray(Hb_l).T @ np.asarray(Hn_l) + 10.0 * np.eye(D))

    # Flat Procrustes O(64) and Abelian commuting SO(2)^28 x O(1)^8 fitted on cal_d0 + cal_d1
    cal_joint_all = d0_data + d1_flat_data
    R_t2_flat, _ = _fit_t2_gs(cal_joint_all, n_ops_t2, abelian=False, n_sweeps=28, seed_gs=52213)
    Q_t2_ab = real_schur_torus_basis(R_t2_out[dom_noun_cl])
    R_t2_ab, _ = _fit_t2_gs(cal_joint_all, n_ops_t2, abelian=True, Q_ab=Q_t2_ab, n_sweeps=28, seed_gs=52214)

    # Also fit closed-form readout for Identity recurrence & BOW mean on cal_d1 so every baseline is fairly decoded!
    def _t2_identity_state(tks: List[int]) -> np.ndarray:
        h = np.zeros(D, dtype=np.float64)
        for tid in tks:
            h = 0.55 * _z_vec(tid) + 0.45 * h
        return h

    def _t2_bow_state(tks: List[int]) -> np.ndarray:
        return np.mean(np.vstack([_z_vec(tid) for tid in tks]), axis=0)

    X_cal_id = np.vstack([_t2_identity_state(tk) for tk, _, _ in d1_flat_data])
    X_cal_bow = np.vstack([_t2_bow_state(tk) for tk, _, _ in d1_flat_data])
    Y_cal_flat = np.vstack([y for _, _, y in d1_flat_data])
    W_id_t2 = fit_procrustes_orthogonal(X_cal_id.T @ Y_cal_flat + 1e-4 * np.eye(D))
    W_bow_t2 = fit_procrustes_orthogonal(X_cal_bow.T @ Y_cal_flat + 1e-4 * np.eye(D))

    E_test_de = E_real_50k[test_noun_ids]  # (40, d_e)

    def _decode_role(h_vec: np.ndarray, slot: int, true_w: str, cand_ws: List[str]) -> Tuple[float, float]:
        proj = h_vec @ P_slot[slot].T  # (d_e,)
        c_scores = [float(np.dot(proj, E_real_50k[noun_to_id[w]])) for w in cand_ws]
        t_idx = cand_ws.index(true_w)
        mx = max(c_scores)
        if c_scores[t_idx] >= mx - 1e-12:
            in_sent = 1.0 / float(sum(1 for sc in c_scores if sc >= mx - 1e-12))
        else:
            in_sent = 0.0
        all_sc = E_test_de @ proj
        top1_40 = 1.0 if int(np.argmax(all_sc)) == test_noun_idx[true_w] else 0.0
        return in_sent, top1_40

    def _eval_t2_split(split_exs: List[Dict[str, Any]], depth_tag: str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        arm_list = [
            "real_en_npd_folded_O64",
            "real_en_flat_procrustes_O64",
            "real_en_abelian_commuting_O64",
            "real_en_identity_recurrent",
            "real_en_bow_mean",
        ]
        res_split: Dict[str, Any] = {}
        joint_vecs: Dict[str, np.ndarray] = {}
        peel_exact_cnt = 0
        max_assoc_err_t2 = 0.0

        for arm in arm_list:
            ms_in, mo_in, es_in, eo_in, j_in = [], [], [], [], []
            ms_40, es_40, j_40 = [], [], []
            for ex in split_exs:
                tks = gpt2_tok.encode(ex["text"], add_special_tokens=False)
                ops = [_tok_cluster(t) for t in tks]
                if depth_tag == "d1":
                    n1 = ex["matrix_subj"]
                    n2 = ex["emb_obj"] if ex["emb_subj"] == n1 else ex["emb_subj"]
                    n3 = ex["matrix_obj"]
                    mat_cands = [n1, n2, n3]
                    emb_cands = [n1, n2]
                    true_es, true_eo = ex["emb_subj"], ex["emb_obj"]
                else:
                    n1, n4 = ex["matrix_subj"], ex["matrix_obj"]
                    n2 = ex["outer_emb_obj"] if ex["outer_emb_subj"] == n1 else ex["outer_emb_subj"]
                    n3 = ex["inner_emb_obj"] if ex["inner_emb_subj"] == n2 else ex["inner_emb_subj"]
                    mat_cands = [n1, n2, n3, n4]
                    emb_cands = [n2, n3]
                    true_es, true_eo = ex["inner_emb_subj"], ex["inner_emb_obj"]

                if arm == "real_en_npd_folded_O64":
                    peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rel_tok_ids, tau_gain=-0.10, max_depth=2)
                    if depth_tag == "d1" and peel["depth"] == 1 and peel["clauses"][0]["orig_start"] == 2 and peel["clauses"][0]["orig_end"] == 5:
                        peel_exact_cnt += 1
                    skel = peel["skeleton"]
                    sk_ops = [_tok_cluster(t) for t in skel]
                    # Build virtual sequence with super-node slot for fold_sequence_with_r_super!
                    X_v, R_v, spans_v, lock_v = [], [], [], []
                    for pos, tid in enumerate(skel):
                        X_v.append(_z_vec(tid))
                        R_v.append(R_t2_out[sk_ops[pos]])
                        if peel["attached_spans"][pos]:
                            sp_idx = len(X_v)
                            X_v.append(np.zeros(D, dtype=np.float64))
                            R_comp = np.eye(D, dtype=np.float64)
                            for _ in peel["attached_spans"][pos]:
                                R_comp = R_comp @ R_t2_locked
                            R_v.append(R_comp)
                            spans_v.append((sp_idx, sp_idx))
                            lock_v.append(R_comp)
                    fres = fold_sequence_with_r_super(
                        np.asarray(X_v), np.asarray(R_v), spans=spans_v,
                        r_locked_override=lock_v, apply_r_super=True, inject_super_state=False,
                    )
                    max_assoc_err_t2 = max(max_assoc_err_t2, fres.max_r_super_orth_err)
                    h_out = fres.outer_state
                    if peel["clauses"]:
                        # Innermost clause is clauses[0] (peeled first!)
                        cl_in = peel["clauses"][0]
                        in_tks = [cl_in["head_tok"]] + cl_in["span_toks"]
                        h_in = _run_t2_seq(in_tks, [_tok_cluster(t) for t in in_tks], R_t2_in)
                    else:
                        h_in = np.zeros(D, dtype=np.float64)
                elif arm == "real_en_flat_procrustes_O64":
                    h_out = _run_t2_seq(tks, ops, R_t2_flat)
                    h_in = h_out
                elif arm == "real_en_abelian_commuting_O64":
                    h_out = _run_t2_seq(tks, ops, R_t2_ab)
                    h_in = h_out
                elif arm == "real_en_identity_recurrent":
                    h_out = _t2_identity_state(tks) @ W_id_t2
                    h_in = h_out
                else:
                    h_out = _t2_bow_state(tks) @ W_bow_t2
                    h_in = h_out

                a_ms_i, a_ms_40 = _decode_role(h_out, 0, ex["matrix_subj"], mat_cands)
                a_mo_i, _ = _decode_role(h_out, 1, ex["matrix_obj"], mat_cands)
                a_es_i, a_es_40 = _decode_role(h_in, 2, true_es, emb_cands)
                a_eo_i, _ = _decode_role(h_in, 3, true_eo, emb_cands)

                ms_in.append(a_ms_i); mo_in.append(a_mo_i)
                es_in.append(a_es_i); eo_in.append(a_eo_i)
                j_in.append(1.0 if (a_ms_i == 1.0 and a_es_i == 1.0) else 0.0)
                ms_40.append(a_ms_40); es_40.append(a_es_40)
                j_40.append(1.0 if (a_ms_40 == 1.0 and a_es_40 == 1.0) else 0.0)

            joint_vecs[arm] = np.asarray(j_in, dtype=np.float64)
            res_split[arm] = {
                "mat_subj_in_sent": round(float(np.mean(ms_in)), 6),
                "mat_obj_in_sent": round(float(np.mean(mo_in)), 6),
                "emb_subj_in_sent": round(float(np.mean(es_in)), 6),
                "emb_obj_in_sent": round(float(np.mean(eo_in)), 6),
                "joint_mat_emb_subj_in_sent": round(float(np.mean(j_in)), 6),
                "mat_subj_40way_top1": round(float(np.mean(ms_40)), 6),
                "emb_subj_40way_top1": round(float(np.mean(es_40)), 6),
                "joint_mat_emb_subj_40way_top1": round(float(np.mean(j_40)), 6),
            }
            print(
                f"  [B2ii Tier2 {depth_tag} {arm:<30}] InSent MatS={np.mean(ms_in)*100:5.1f}% EmbS={np.mean(es_in)*100:5.1f}% "
                f"Joint={np.mean(j_in)*100:5.1f}% | 40way MatS={np.mean(ms_40)*100:5.1f}% EmbS={np.mean(es_40)*100:5.1f}% Joint={np.mean(j_40)*100:5.1f}%",
                flush=True,
            )
        if depth_tag == "d1":
            res_split["_npd_exact_span_acc"] = round(peel_exact_cnt / float(len(split_exs)), 6)
        res_split["_max_r_super_orth_err"] = float(f"{max_assoc_err_t2:.3e}")
        return res_split, joint_vecs

    t2_d1_res, t2_d1_jv = _eval_t2_split(test_d1, "d1")
    t2_d2_res, t2_d2_jv = _eval_t2_split(test_d2, "d2")

    # Frozen Holm-6 contrasts on Tier 2 Joint Matrix+Embedded Subject In-Sentence Decoding (d1 & d2)
    t2_contrast_specs = [
        ("d1_npd_vs_flat", "real_en_npd_folded_O64", "real_en_flat_procrustes_O64", t2_d1_jv),
        ("d1_npd_vs_abelian", "real_en_npd_folded_O64", "real_en_abelian_commuting_O64", t2_d1_jv),
        ("d1_npd_vs_bow", "real_en_npd_folded_O64", "real_en_bow_mean", t2_d1_jv),
        ("d2_npd_vs_flat", "real_en_npd_folded_O64", "real_en_flat_procrustes_O64", t2_d2_jv),
        ("d2_npd_vs_abelian", "real_en_npd_folded_O64", "real_en_abelian_commuting_O64", t2_d2_jv),
        ("d2_npd_vs_bow", "real_en_npd_folded_O64", "real_en_bow_mean", t2_d2_jv),
    ]
    t2_ps, t2_tmp = [], []
    for cid, a_arm, b_arm, jv in t2_contrast_specs:
        st = paired_bootstrap_ci(jv[a_arm], jv[b_arm], n_boot=N_BOOT, seed=42)
        t2_ps.append(st["p_2s"])
        t2_tmp.append((cid, st))
    t2_contrasts = {}
    for (cid, st), ph in zip(t2_tmp, holm_adjust(t2_ps)):
        st["p_holm6"] = round(float(ph), 6)
        t2_contrasts[cid] = st

    # Span-peeling audit on the 60 hand-verified nested-clause pairs (120 sentences) for BOTH peelers!
    span_audit = {"npd_rel_bridge": {"d1_exact": 0, "d1_tot": 0, "d2_inner_exact": 0, "d2_tot": 0},
                  "npd_pure_bridge": {"d1_exact": 0, "d1_tot": 0, "d2_inner_exact": 0, "d2_tot": 0}}
    for p in nested_pairs_60:
        for side in ("a", "b"):
            tks = gpt2_tok.encode(p[side], add_special_tokens=False)
            for pname, rset, tg in [("npd_rel_bridge", rel_tok_ids, -0.10), ("npd_pure_bridge", None, tau_pure)]:
                peel = peel_real_english_npd(tks, U64, W64, rel_token_ids=rset, tau_gain=tg, max_depth=2)
                if p["stratum"] != "depth2_nested_rc_20":
                    span_audit[pname]["d1_tot"] += 1
                    if peel["clauses"] and (peel["clauses"][0]["orig_start"], peel["clauses"][0]["orig_end"]) == p[f"{side}_span_words"]:
                        span_audit[pname]["d1_exact"] += 1
                else:
                    span_audit[pname]["d2_tot"] += 1
                    if peel["clauses"] and (peel["clauses"][0]["orig_start"], peel["clauses"][0]["orig_end"]) == p[f"{side}_inner_span_words"]:
                        span_audit[pname]["d2_inner_exact"] += 1

    return {
        "disjoint_split_sizes": {
            "cal_nouns": len(CAL_NOUNS_40), "test_nouns": len(TEST_NOUNS_40),
            "cal_verbs": len(CAL_VERBS_16), "test_verbs": len(TEST_VERBS_16),
            "cal_d0": len(cal_d0), "cal_d1": len(cal_d1),
            "test_d1": len(test_d1), "test_d2": len(test_d2),
        },
        "tier1_unsupervised_trigram_readout": tier1_res,
        "tier2_real_english_50k_gauge": {
            "unsupervised_clustering": {
                "n_clusters": n_ops_t2,
                "cal_purity": round(cal_purity, 6),
                "zero_shot_unseen_test_noun_cluster_acc": round(zs_test_noun_cl_acc, 6),
                "zero_shot_unseen_test_verb_cluster_acc": round(zs_test_verb_cl_acc, 6),
            },
            "cal_d1_npd_exact_span_acc": round(cal_d1_exact_peel / float(len(cal_d1)), 6),
            "invariants": {
                "max_orth_err_npd_out": float(f"{max_orthogonality_error(R_t2_out):.3e}"),
                "max_orth_err_npd_in": float(f"{max_orthogonality_error(R_t2_in):.3e}"),
                "max_orth_err_flat": float(f"{max_orthogonality_error(R_t2_flat):.3e}"),
                "max_orth_err_abelian": float(f"{max_orthogonality_error(R_t2_ab):.3e}"),
                "max_commutator_abelian": float(f"{max_pairwise_commutator(R_t2_ab, n_ops_t2):.3e}"),
            },
            "test_d1_unseen_nouns_verbs": t2_d1_res,
            "test_d2_zero_shot_doubly_nested": t2_d2_res,
            "paired_contrasts_holm6": t2_contrasts,
        },
        "nested60_span_boundary_audit": span_audit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# PART B3: Analytical Signed Reflection Operator R_not in O(128) (det = -1)
# =============================================================================

def _build_signed_reflection(
    A_pos: np.ndarray,
    A_neg: np.ndarray,
    k_odd: int,
    method: str,
) -> np.ndarray:
    """
    Construct exact analytical rank-k orthogonal reflection R_not = I - 2 Q_k Q_k^T in O(d):
      - Guarantees exact R^T R = I, exact R^2 = I, and exact det(R) = (-1)^k = -1 for odd k.
      - method == 'svd_diff': Q_k = top-k right singular vectors of D_ant = A_pos - A_neg.
      - method == 'involutory_procrustes': Q_k = top-k eigenvectors of the exact Ky Fan variational
        matrix H_inv = (1/n) sum_i (d_i d_i^T - 4 m_i m_i^T) minimizing sum ||u_i^+ R - u_i^-||^2.
    """
    assert k_odd % 2 == 1 and 1 <= k_odd < A_pos.shape[1]
    d = A_pos.shape[1]
    D_ant = A_pos - A_neg
    if method == "svd_diff":
        _, _, Vt = np.linalg.svd(D_ant, full_matrices=False)
        Q_k = Vt[:k_odd].T
    elif method == "involutory_procrustes":
        M_mid = 0.5 * (A_pos + A_neg)
        H_inv = (D_ant.T @ D_ant - 4.0 * (M_mid.T @ M_mid)) / float(len(A_pos))
        H_inv = 0.5 * (H_inv + H_inv.T)
        evals, evecs = np.linalg.eigh(H_inv)
        order = np.argsort(evals)[::-1]
        Q_k = evecs[:, order[:k_odd]]
    else:
        raise ValueError(method)
    R = np.eye(d, dtype=np.float64) - 2.0 * (Q_k @ Q_k.T)
    return R


def _random_signed_reflection(d: int, k_odd: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    Q, _ = np.linalg.qr(rng.standard_normal((d, k_odd)))
    return np.eye(d, dtype=np.float64) - 2.0 * (Q @ Q.T)


def _embed_sentence_with_not_operator(
    ids: List[int],
    U: np.ndarray,
    W: np.ndarray,
    slot_map: np.ndarray,
    R_uu: Optional[np.ndarray],
    R_ww: Optional[np.ndarray],
    *,
    not_tok_id: int,
    mode: str,
    alpha_gauge: float,
    R_not_u: Optional[np.ndarray] = None,
    R_not_w: Optional[np.ndarray] = None,
    shift_u: Optional[np.ndarray] = None,
    shift_w: Optional[np.ndarray] = None,
    shift_eta: float = 0.0,
) -> np.ndarray:
    """
    Prefix-scope negation operator composition:
      - Each `" not"` token multiplies the local predicate gauge G <- G @ R_not (or increments
        additive shift count `not_cnt += 1` for the abelian additive-shift baseline) without
        injecting lexical noise.
      - When the next non-negation content token arrives, its fiber vectors are transformed by G
        (giving exact identity G = R_not^2 = I on `"not not [adj]"`, <= 1e-14!) and G resets to I.
      - The transformed token stream is then composed by `cc_mean` or `cc_procrustes_gauge`!
    """
    d = U.shape[1]
    Gu = np.eye(d, dtype=np.float64)
    Gw = np.eye(d, dtype=np.float64)
    not_cnt = 0

    eff_ids: List[int] = []
    U_seq: List[np.ndarray] = []
    W_seq: List[np.ndarray] = []

    for wid in ids:
        if wid == not_tok_id:
            if R_not_u is not None and R_not_w is not None:
                Gu = Gu @ R_not_u
                Gw = Gw @ R_not_w
            not_cnt += 1
            continue
        u_t = U[wid].copy()
        w_t = W[wid].copy()
        if R_not_u is not None and R_not_w is not None:
            if not_cnt > 0:
                u_t = u_t @ Gu
                w_t = w_t @ Gw
                Gu = np.eye(d, dtype=np.float64)
                Gw = np.eye(d, dtype=np.float64)
                not_cnt = 0
        elif shift_u is not None and shift_w is not None:
            if not_cnt > 0:
                u_t = row_l2_normalize(u_t + (not_cnt * shift_eta) * shift_u)
                w_t = row_l2_normalize(w_t + (not_cnt * shift_eta) * shift_w)
                not_cnt = 0
        eff_ids.append(wid)
        U_seq.append(u_t)
        W_seq.append(w_t)

    L = len(eff_ids)
    if mode == "mean":
        inv_s2 = 1.0 / math.sqrt(2.0)
        Z_eff = np.vstack([np.concatenate([u * inv_s2, w * inv_s2]) for u, w in zip(U_seq, W_seq)])
        return row_l2_normalize(np.mean(Z_eff, axis=0))

    # Bidirectional Procrustes gauge transport on the scope-reflected token fibers
    a = float(alpha_gauge)
    one_m_a = 1.0 - a
    H_f = np.empty((L, d), dtype=np.float64)
    h = np.zeros(d, dtype=np.float64)
    for t in range(L):
        if t == 0:
            h = U_seq[t].copy()
        else:
            rot = h @ R_uu[int(slot_map[eff_ids[t]])].astype(np.float64, copy=False)
            cand = one_m_a * U_seq[t] + a * rot
            n = float(np.linalg.norm(cand))
            h = cand / n if n > 1e-12 else U_seq[t].copy()
        H_f[t] = h

    H_b = np.empty((L, d), dtype=np.float64)
    hb = np.zeros(d, dtype=np.float64)
    for t in range(L - 1, -1, -1):
        if t == L - 1:
            hb = W_seq[t].copy()
        else:
            rot_b = hb @ R_ww[int(slot_map[eff_ids[t]])].astype(np.float64, copy=False)
            cand_b = one_m_a * W_seq[t] + a * rot_b
            nb = float(np.linalg.norm(cand_b))
            hb = cand_b / nb if nb > 1e-12 else W_seq[t].copy()
        H_b[t] = hb

    vf = row_l2_normalize(np.mean(H_f, axis=0))
    vb = row_l2_normalize(np.mean(H_b, axis=0))
    return row_l2_normalize(np.concatenate([vf, vb], axis=0))


def run_part_b3(
    gpt2_tok: Any,
    U64: np.ndarray,
    W64: np.ndarray,
    Z64: np.ndarray,
    slot_map: np.ndarray,
    bank_uu: Dict[str, Any],
    bank_ww: Dict[str, Any],
    alpha_sent: float,
    val_ids_list: List[List[int]],
    gpt2_h: Dict[str, Dict[int, np.ndarray]],
    qwen_h: Dict[str, Dict[int, np.ndarray]],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n=== PART B3: Analytical Signed Reflection R_not in O(128) (det=-1, R^2=I) ===", flush=True)
    b3 = build_b3_antonym_splits()
    not_tok_id = gpt2_tok.encode(" not", add_special_tokens=False)[0]
    d = U64.shape[1]

    def _wid(w: str) -> int:
        return gpt2_tok.encode(" " + w, add_special_tokens=False)[0]

    # Calibration 60 pairs
    cal_pos_ids = np.array([_wid(p) for p, _ in b3["cal_60"]], dtype=np.int64)
    cal_neg_ids = np.array([_wid(a) for _, a in b3["cal_60"]], dtype=np.int64)
    val_pos_ids = np.array([_wid(p) for p, _ in b3["val_20"]], dtype=np.int64)
    val_neg_ids = np.array([_wid(a) for _, a in b3["val_20"]], dtype=np.int64)
    te_pos_ids = np.array([_wid(t["pos"]) for t in b3["test_40"]], dtype=np.int64)
    te_ant_ids = np.array([_wid(t["ant"]) for t in b3["test_40"]], dtype=np.int64)
    te_syn_ids = np.array([_wid(t["syn"]) for t in b3["test_40"]], dtype=np.int64)
    neut_ids = np.array([_wid(w) for w in b3["neutral_nouns_40"]], dtype=np.int64)

    # ---- Strictly val_20-only odd-rank k* & constructor selection (ZERO test peeking!) ----
    k_grid = [1, 3, 5, 7, 9, 11, 15, 21]
    val_sweep: Dict[str, Dict[str, Any]] = {"svd_diff": {}, "involutory_procrustes": {}}
    best_per_method: Dict[str, Tuple[int, float]] = {}

    def _word_bidir_delta(Ru: np.ndarray, Rw: np.ndarray, p_ids: np.ndarray, n_ids: np.ndarray) -> float:
        inv_s2 = 1.0 / math.sqrt(2.0)
        Zp = Z64[p_ids]
        Zn = Z64[n_ids]
        Zp_r = np.hstack([(U64[p_ids] @ Ru) * inv_s2, (W64[p_ids] @ Rw) * inv_s2])
        Zn_r = np.hstack([(U64[n_ids] @ Ru) * inv_s2, (W64[n_ids] @ Rw) * inv_s2])
        d_fwd = np.sum(Zp_r * Zn, axis=1) - np.sum(Zp * Zn, axis=1)
        d_rev = np.sum(Zn_r * Zp, axis=1) - np.sum(Zn * Zp, axis=1)
        return float(0.5 * (np.mean(d_fwd) + np.mean(d_rev)))

    for meth in ("svd_diff", "involutory_procrustes"):
        bk, bv = 1, -1e9
        for k_odd in k_grid:
            Ru = _build_signed_reflection(U64[cal_pos_ids], U64[cal_neg_ids], k_odd, meth)
            Rw = _build_signed_reflection(W64[cal_pos_ids], W64[cal_neg_ids], k_odd, meth)
            sc = _word_bidir_delta(Ru, Rw, val_pos_ids, val_neg_ids)
            val_sweep[meth][str(k_odd)] = round(sc, 6)
            if sc > bv:
                bv = sc
                bk = k_odd
        best_per_method[meth] = (bk, bv)
        print(f"  [B3 val_20 sweep] {meth:<22} best_k={bk:2d} val_bidir_delta={bv:+.6f} | grid={val_sweep[meth]}", flush=True)

    hero_method = "involutory_procrustes" if best_per_method["involutory_procrustes"][1] >= best_per_method["svd_diff"][1] else "svd_diff"
    hero_k = best_per_method[hero_method][0]
    Ru_hero = _build_signed_reflection(U64[cal_pos_ids], U64[cal_neg_ids], hero_k, hero_method)
    Rw_hero = _build_signed_reflection(W64[cal_pos_ids], W64[cal_neg_ids], hero_k, hero_method)

    # Also build the secondary reflection constructor at its own val-locked k* for full transparency!
    alt_method = "svd_diff" if hero_method == "involutory_procrustes" else "involutory_procrustes"
    alt_k = best_per_method[alt_method][0]
    Ru_alt = _build_signed_reflection(U64[cal_pos_ids], U64[cal_neg_ids], alt_k, alt_method)
    Rw_alt = _build_signed_reflection(W64[cal_pos_ids], W64[cal_neg_ids], alt_k, alt_method)

    # Additive shift baseline (tuned strictly on val_20: forward-tuned AND bidirectional-tuned!)
    delta_u_dir = row_l2_normalize(np.mean(U64[cal_neg_ids] - U64[cal_pos_ids], axis=0))
    delta_w_dir = row_l2_normalize(np.mean(W64[cal_neg_ids] - W64[cal_pos_ids], axis=0))
    eta_grid = [0.10, 0.20, 0.35, 0.50, 0.75, 1.00]
    val_eta_sweep = {}
    best_eta_fwd, best_sc_fwd = 0.10, -1e9
    best_eta_bidir, best_sc_bidir = 0.10, -1e9
    inv_s2 = 1.0 / math.sqrt(2.0)
    for eta in eta_grid:
        Zp = Z64[val_pos_ids]
        Zn = Z64[val_neg_ids]
        Zp_s = np.hstack([row_l2_normalize(U64[val_pos_ids] + eta * delta_u_dir[None, :]) * inv_s2,
                          row_l2_normalize(W64[val_pos_ids] + eta * delta_w_dir[None, :]) * inv_s2])
        Zn_s = np.hstack([row_l2_normalize(U64[val_neg_ids] + eta * delta_u_dir[None, :]) * inv_s2,
                          row_l2_normalize(W64[val_neg_ids] + eta * delta_w_dir[None, :]) * inv_s2])
        df = float(np.mean(np.sum(Zp_s * Zn, axis=1) - np.sum(Zp * Zn, axis=1)))
        dr = float(np.mean(np.sum(Zn_s * Zp, axis=1) - np.sum(Zn * Zp, axis=1)))
        db = 0.5 * (df + dr)
        val_eta_sweep[str(eta)] = {"fwd": round(df, 6), "rev": round(dr, 6), "bidir": round(db, 6)}
        if df > best_sc_fwd:
            best_sc_fwd, best_eta_fwd = df, eta
        if db > best_sc_bidir:
            best_sc_bidir, best_eta_bidir = db, eta
    print(f"  [B3 val_20 shift] best_eta_fwd={best_eta_fwd} (fwd={best_sc_fwd:+.5f}), best_eta_bidir={best_eta_bidir} (bidir={best_sc_bidir:+.5f})", flush=True)

    # Exact algebraic invariants of hero R_not in O(128)
    alg_inv = {
        "hero_method_val_selected": hero_method,
        "hero_rank_k_val_selected": hero_k,
        "alt_method": alt_method,
        "alt_rank_k_val_selected": alt_k,
        "det_R_not_U": round(float(np.linalg.det(Ru_hero)), 12),
        "det_R_not_W": round(float(np.linalg.det(Rw_hero)), 12),
        "max_orth_err_U": float(f"{max_orthogonality_error(Ru_hero):.3e}"),
        "max_orth_err_W": float(f"{max_orthogonality_error(Rw_hero):.3e}"),
        "involution_err_R2_I_U": float(f"{float(np.linalg.norm(Ru_hero @ Ru_hero - np.eye(d), ord='fro')):.3e}"),
        "involution_err_R2_I_W": float(f"{float(np.linalg.norm(Rw_hero @ Rw_hero - np.eye(d), ord='fro')):.3e}"),
    }

    # ---- Word-Level Evaluation on Strictly Unseen test_40 (80 bidirectional queries + 40 synonyms + 40 neutrals) ----
    pool80_ids = np.concatenate([te_pos_ids, te_ant_ids])  # 0..39 = pos, 40..79 = ant
    Z_pool80 = Z64[pool80_ids]

    def _eval_word_operator(
        transform_fn,
        label: str,
    ) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        Zp = Z64[te_pos_ids]
        Za = Z64[te_ant_ids]
        Zs = Z64[te_syn_ids]
        Zn = Z64[neut_ids]

        Zp_t = transform_fn(te_pos_ids, 1)
        Za_t = transform_fn(te_ant_ids, 1)
        Zn_t = transform_fn(neut_ids, 1)
        Zp_tt = transform_fn(te_pos_ids, 2)  # Double negation!

        d_fwd = np.sum(Zp_t * Za, axis=1) - np.sum(Zp * Za, axis=1)
        d_rev = np.sum(Za_t * Zp, axis=1) - np.sum(Za * Zp, axis=1)
        d_bidir = np.concatenate([d_fwd, d_rev])
        d_syn = np.sum(Zp_t * Zs, axis=1) - np.sum(Zp * Zs, axis=1)
        spec_margin = d_fwd - d_syn

        # Pairwise 2-way flip: is R(pos) closer to ant than to pos? (and R(ant) closer to pos than to ant?)
        flip_fwd = (np.sum(Zp_t * Za, axis=1) > np.sum(Zp_t * Zp, axis=1)).astype(np.float64)
        flip_rev = (np.sum(Za_t * Zp, axis=1) > np.sum(Za_t * Za, axis=1)).astype(np.float64)
        flip_bidir = np.concatenate([flip_fwd, flip_rev])

        # 80-way unseen-pool retrieval (excluding self from candidates -> 79 other unseen test adjectives)
        Q80 = np.vstack([Zp_t, Za_t])
        S80 = Q80 @ Z_pool80.T
        t1_80, t5_80, mrr_80 = [], [], []
        for i in range(80):
            tgt = (i + 40) % 80
            S80[i, i] = -1e9  # exclude query word itself
            rk = int(np.sum(S80[i] > S80[i, tgt]))
            t1_80.append(1.0 if rk == 0 else 0.0)
            t5_80.append(1.0 if rk < 5 else 0.0)
            mrr_80.append(1.0 / float(rk + 1))

        # Neutral vs polar self-retention selectivity
        ret_neut = np.sum(Zn_t * Zn, axis=1)
        ret_polar = np.concatenate([np.sum(Zp_t * Zp, axis=1), np.sum(Za_t * Za, axis=1)])
        double_neg_err = float(np.max(np.linalg.norm(Zp_tt - Zp, axis=1)))

        rec = {
            "delta_cos_fwd_40": round(float(np.mean(d_fwd)), 6),
            "frac_pos_fwd_40": round(float(np.mean(d_fwd > 0.0)), 6),
            "delta_cos_rev_40": round(float(np.mean(d_rev)), 6),
            "frac_pos_rev_40": round(float(np.mean(d_rev > 0.0)), 6),
            "delta_cos_bidir_80": round(float(np.mean(d_bidir)), 6),
            "frac_pos_bidir_80": round(float(np.mean(d_bidir > 0.0)), 6),
            "pairwise_flip_acc_bidir_80": round(float(np.mean(flip_bidir)), 6),
            "pool80_antonym_top1": round(float(np.mean(t1_80)), 6),
            "pool80_antonym_top5": round(float(np.mean(t5_80)), 6),
            "pool80_antonym_mrr": round(float(np.mean(mrr_80)), 6),
            "delta_cos_to_syn_40": round(float(np.mean(d_syn)), 6),
            "specificity_margin_ant_minus_syn_40": round(float(np.mean(spec_margin)), 6),
            "frac_spec_positive_40": round(float(np.mean(spec_margin > 0.0)), 6),
            "neutral_self_retention_40": round(float(np.mean(ret_neut)), 6),
            "polar_self_retention_80": round(float(np.mean(ret_polar)), 6),
            "neutral_minus_polar_selectivity": round(float(np.mean(ret_neut) - np.mean(ret_polar)), 6),
            "double_negation_max_l2_err_40": float(f"{double_neg_err:.3e}"),
        }
        vecs = {"d_fwd": d_fwd, "d_rev": d_rev, "d_bidir": d_bidir, "d_syn": d_syn, "spec": spec_margin, "ret_neut": ret_neut, "ret_polar": ret_polar}
        print(
            f"  [B3 Word {label:<28}] bidir_dcos={rec['delta_cos_bidir_80']:+.4f} (fwd={rec['delta_cos_fwd_40']:+.4f} rev={rec['delta_cos_rev_40']:+.4f}, "
            f"+%={rec['frac_pos_bidir_80']*100:4.1f}%) | syn={rec['delta_cos_to_syn_40']:+.4f} spec={rec['specificity_margin_ant_minus_syn_40']:+.4f} | "
            f"80wT1={rec['pool80_antonym_top1']*100:4.1f}% neut-pol={rec['neutral_minus_polar_selectivity']:+.4f} | R2err={rec['double_negation_max_l2_err_40']:.1e}",
            flush=True,
        )
        return rec, vecs

    def _refl_fn(Ru: np.ndarray, Rw: np.ndarray):
        def _f(ids_arr: np.ndarray, power: int) -> np.ndarray:
            Up, Wp = U64[ids_arr], W64[ids_arr]
            for _ in range(power):
                Up = Up @ Ru
                Wp = Wp @ Rw
            return np.hstack([Up * inv_s2, Wp * inv_s2])
        return _f

    def _shift_fn(eta: float):
        def _f(ids_arr: np.ndarray, power: int) -> np.ndarray:
            Up = row_l2_normalize(U64[ids_arr] + (power * eta) * delta_u_dir[None, :])
            Wp = row_l2_normalize(W64[ids_arr] + (power * eta) * delta_w_dir[None, :])
            return np.hstack([Up * inv_s2, Wp * inv_s2])
        return _f

    word_arms: Dict[str, Any] = {}
    word_vecs: Dict[str, Dict[str, np.ndarray]] = {}
    word_arms["R_not_hero"], word_vecs["R_not_hero"] = _eval_word_operator(_refl_fn(Ru_hero, Rw_hero), f"R_not_hero({hero_method},k={hero_k})")
    word_arms["R_not_alt"], word_vecs["R_not_alt"] = _eval_word_operator(_refl_fn(Ru_alt, Rw_alt), f"R_not_alt({alt_method},k={alt_k})")
    word_arms["abelian_antonym_shift_fwd"], word_vecs["abelian_antonym_shift_fwd"] = _eval_word_operator(_shift_fn(best_eta_fwd), f"abelian_shift_fwd(eta={best_eta_fwd})")
    word_arms["abelian_antonym_shift_bidir"], word_vecs["abelian_antonym_shift_bidir"] = _eval_word_operator(_shift_fn(best_eta_bidir), f"abelian_shift_bidir(eta={best_eta_bidir})")

    # Matched-rank random det=-1 reflection null averaged over 20 random draws (seeds 53001..53020)
    rand_u_list = [_random_signed_reflection(d, hero_k, 53001 + i) for i in range(20)]
    rand_w_list = [_random_signed_reflection(d, hero_k, 54001 + i) for i in range(20)]
    r_d_fwd_m, r_d_rev_m, r_d_syn_m, r_rn_m, r_rp_m = [], [], [], [], []
    r_flip_m, r_t1_m, r_t5_m, r_mrr_m = [], [], [], []
    for i_r in range(20):
        rec_r, vec_r = _eval_word_operator(_refl_fn(rand_u_list[i_r], rand_w_list[i_r]), f"rand_null_{i_r}") if i_r == 0 else (None, None)
        if i_r > 0:
            Zp, Za, Zs, Zn = Z64[te_pos_ids], Z64[te_ant_ids], Z64[te_syn_ids], Z64[neut_ids]
            f_r = _refl_fn(rand_u_list[i_r], rand_w_list[i_r])
            Zp_t, Za_t, Zn_t = f_r(te_pos_ids, 1), f_r(te_ant_ids, 1), f_r(neut_ids, 1)
            df = np.sum(Zp_t * Za, axis=1) - np.sum(Zp * Za, axis=1)
            dr = np.sum(Za_t * Zp, axis=1) - np.sum(Za * Zp, axis=1)
            ds = np.sum(Zp_t * Zs, axis=1) - np.sum(Zp * Zs, axis=1)
            rn = np.sum(Zn_t * Zn, axis=1)
            rp = np.concatenate([np.sum(Zp_t * Zp, axis=1), np.sum(Za_t * Za, axis=1)])
            vec_r = {"d_fwd": df, "d_rev": dr, "d_syn": ds, "ret_neut": rn, "ret_polar": rp}
            fl = np.concatenate([(np.sum(Zp_t * Za, axis=1) > np.sum(Zp_t * Zp, axis=1)).astype(np.float64),
                                 (np.sum(Za_t * Zp, axis=1) > np.sum(Za_t * Za, axis=1)).astype(np.float64)])
            r_flip_m.append(float(np.mean(fl)))
            S80 = np.vstack([Zp_t, Za_t]) @ Z_pool80.T
            t1v, t5v, mv = [], [], []
            for ii in range(80):
                tgt = (ii + 40) % 80
                S80[ii, ii] = -1e9
                rk = int(np.sum(S80[ii] > S80[ii, tgt]))
                t1v.append(1.0 if rk == 0 else 0.0); t5v.append(1.0 if rk < 5 else 0.0); mv.append(1.0 / (rk + 1.0))
            r_t1_m.append(float(np.mean(t1v))); r_t5_m.append(float(np.mean(t5v))); r_mrr_m.append(float(np.mean(mv)))
        else:
            r_flip_m.append(rec_r["pairwise_flip_acc_bidir_80"])
            r_t1_m.append(rec_r["pool80_antonym_top1"])
            r_t5_m.append(rec_r["pool80_antonym_top5"])
            r_mrr_m.append(rec_r["pool80_antonym_mrr"])
        r_d_fwd_m.append(vec_r["d_fwd"]); r_d_rev_m.append(vec_r["d_rev"]); r_d_syn_m.append(vec_r["d_syn"])
        r_rn_m.append(vec_r["ret_neut"]); r_rp_m.append(vec_r["ret_polar"])

    r_df_avg = np.mean(np.vstack(r_d_fwd_m), axis=0)
    r_dr_avg = np.mean(np.vstack(r_d_rev_m), axis=0)
    r_db_avg = np.concatenate([r_df_avg, r_dr_avg])
    r_ds_avg = np.mean(np.vstack(r_d_syn_m), axis=0)
    r_rn_avg = np.mean(np.vstack(r_rn_m), axis=0)
    r_rp_avg = np.mean(np.vstack(r_rp_m), axis=0)
    word_arms["random_det_minus1_reflection_20draw"] = {
        "delta_cos_fwd_40": round(float(np.mean(r_df_avg)), 6),
        "frac_pos_fwd_40": round(float(np.mean(r_df_avg > 0.0)), 6),
        "delta_cos_rev_40": round(float(np.mean(r_dr_avg)), 6),
        "frac_pos_rev_40": round(float(np.mean(r_dr_avg > 0.0)), 6),
        "delta_cos_bidir_80": round(float(np.mean(r_db_avg)), 6),
        "frac_pos_bidir_80": round(float(np.mean(r_db_avg > 0.0)), 6),
        "pairwise_flip_acc_bidir_80": round(float(np.mean(r_flip_m)), 6),
        "pool80_antonym_top1": round(float(np.mean(r_t1_m)), 6),
        "pool80_antonym_top5": round(float(np.mean(r_t5_m)), 6),
        "pool80_antonym_mrr": round(float(np.mean(r_mrr_m)), 6),
        "delta_cos_to_syn_40": round(float(np.mean(r_ds_avg)), 6),
        "specificity_margin_ant_minus_syn_40": round(float(np.mean(r_df_avg - r_ds_avg)), 6),
        "neutral_self_retention_40": round(float(np.mean(r_rn_avg)), 6),
        "polar_self_retention_80": round(float(np.mean(r_rp_avg)), 6),
        "neutral_minus_polar_selectivity": round(float(np.mean(r_rn_avg) - np.mean(r_rp_avg)), 6),
    }
    word_vecs["random_det_minus1_reflection_20draw"] = {
        "d_fwd": r_df_avg, "d_rev": r_dr_avg, "d_bidir": r_db_avg, "d_syn": r_ds_avg,
        "spec": r_df_avg - r_ds_avg, "ret_neut": r_rn_avg, "ret_polar": r_rp_avg,
    }

    # ---- Full-Sentence-Level Bidirectional Evaluation (80 triplets + 40 double-neg + 40 syn specificity) ----
    ts = b3["test_sentences_40"]
    s_pos_ids = [gpt2_tok.encode(x["s_pos"], add_special_tokens=False) for x in ts]
    s_np_ids = [gpt2_tok.encode(x["s_not_pos"], add_special_tokens=False) for x in ts]
    s_nnp_ids = [gpt2_tok.encode(x["s_not_not_pos"], add_special_tokens=False) for x in ts]
    s_ant_ids = [gpt2_tok.encode(x["s_ant"], add_special_tokens=False) for x in ts]
    s_na_ids = [gpt2_tok.encode(x["s_not_ant"], add_special_tokens=False) for x in ts]
    s_syn_ids = [gpt2_tok.encode(x["s_syn"], add_special_tokens=False) for x in ts]

    # Precompute val centering vectors for cc_mean and cc_procrustes_gauge
    mu_val_mean = np.mean(np.vstack([embed_sentence_coherence_capital(ids, Z64, mode="mean") for ids in val_ids_list]), axis=0)
    mu_val_proc = np.mean(np.vstack([
        transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], alpha_gauge=alpha_sent, pool="mean")
        for ids in val_ids_list
    ]), axis=0)

    def _eval_sent_arm(embed_fn, mu_val: np.ndarray, label: str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        E_pos = np.vstack([embed_fn(ids) for ids in s_pos_ids])
        E_np = np.vstack([embed_fn(ids) for ids in s_np_ids])
        E_nnp = np.vstack([embed_fn(ids) for ids in s_nnp_ids])
        E_ant = np.vstack([embed_fn(ids) for ids in s_ant_ids])
        E_na = np.vstack([embed_fn(ids) for ids in s_na_ids])
        E_syn = np.vstack([embed_fn(ids) for ids in s_syn_ids])

        dn_err = float(np.max(np.linalg.norm(E_nnp - E_pos, axis=1)))
        C_pos, C_np, C_ant, C_na, C_syn = (
            _center_unit(E_pos, mu_val), _center_unit(E_np, mu_val),
            _center_unit(E_ant, mu_val), _center_unit(E_na, mu_val), _center_unit(E_syn, mu_val),
        )
        d_fwd = np.sum(C_np * C_ant, axis=1) - np.sum(C_pos * C_ant, axis=1)
        d_rev = np.sum(C_na * C_pos, axis=1) - np.sum(C_ant * C_pos, axis=1)
        d_bidir = np.concatenate([d_fwd, d_rev])
        d_syn = np.sum(C_np * C_syn, axis=1) - np.sum(C_pos * C_syn, axis=1)
        spec = d_fwd - d_syn
        rec = {
            "delta_cos_fwd_40": round(float(np.mean(d_fwd)), 6),
            "frac_pos_fwd_40": round(float(np.mean(d_fwd > 0.0)), 6),
            "delta_cos_rev_40": round(float(np.mean(d_rev)), 6),
            "frac_pos_rev_40": round(float(np.mean(d_rev > 0.0)), 6),
            "delta_cos_bidir_80": round(float(np.mean(d_bidir)), 6),
            "frac_pos_bidir_80": round(float(np.mean(d_bidir > 0.0)), 6),
            "delta_cos_to_syn_40": round(float(np.mean(d_syn)), 6),
            "specificity_margin_40": round(float(np.mean(spec)), 6),
            "frac_spec_positive_40": round(float(np.mean(spec > 0.0)), 6),
            "double_neg_sent_max_l2_err_40": float(f"{dn_err:.3e}"),
        }
        print(
            f"  [B3 Sent {label:<30}] bidir={rec['delta_cos_bidir_80']:+.4f} (+%={rec['frac_pos_bidir_80']*100:4.1f}%) "
            f"fwd={rec['delta_cos_fwd_40']:+.4f} rev={rec['delta_cos_rev_40']:+.4f} | "
            f"syn={rec['delta_cos_to_syn_40']:+.4f} spec={rec['specificity_margin_40']:+.4f} | dn_err={rec['double_neg_sent_max_l2_err_40']:.1e}",
            flush=True,
        )
        return rec, {"d_fwd": d_fwd, "d_rev": d_rev, "d_bidir": d_bidir, "d_syn": d_syn, "spec": spec}

    sent_arms: Dict[str, Any] = {}
    sent_vecs: Dict[str, Dict[str, np.ndarray]] = {}

    sent_arms["cc_procrustes_gauge_plus_R_not_hero"], sent_vecs["cc_procrustes_gauge_plus_R_not_hero"] = _eval_sent_arm(
        lambda ids: _embed_sentence_with_not_operator(
            ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"],
            not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent, R_not_u=Ru_hero, R_not_w=Rw_hero,
        ),
        mu_val_proc, "cc_proc + R_not_hero",
    )
    sent_arms["cc_mean_plus_R_not_hero"], sent_vecs["cc_mean_plus_R_not_hero"] = _eval_sent_arm(
        lambda ids: _embed_sentence_with_not_operator(
            ids, U64, W64, slot_map, None, None,
            not_tok_id=not_tok_id, mode="mean", alpha_gauge=alpha_sent, R_not_u=Ru_hero, R_not_w=Rw_hero,
        ),
        mu_val_mean, "cc_mean + R_not_hero",
    )
    sent_arms["cc_procrustes_gauge_plus_R_not_alt"], sent_vecs["cc_procrustes_gauge_plus_R_not_alt"] = _eval_sent_arm(
        lambda ids: _embed_sentence_with_not_operator(
            ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"],
            not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent, R_not_u=Ru_alt, R_not_w=Rw_alt,
        ),
        mu_val_proc, "cc_proc + R_not_alt",
    )
    sent_arms["cc_procrustes_gauge"], sent_vecs["cc_procrustes_gauge"] = _eval_sent_arm(
        lambda ids: transport_sentence_bidirectional_gauge(
            ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], alpha_gauge=alpha_sent, pool="mean",
        ),
        mu_val_proc, "cc_procrustes_gauge",
    )
    sent_arms["cc_mean"], sent_vecs["cc_mean"] = _eval_sent_arm(
        lambda ids: embed_sentence_coherence_capital(ids, Z64, mode="mean"),
        mu_val_mean, "cc_mean",
    )
    sent_arms["abelian_antonym_shift_fwd"], sent_vecs["abelian_antonym_shift_fwd"] = _eval_sent_arm(
        lambda ids: _embed_sentence_with_not_operator(
            ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"],
            not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent,
            shift_u=delta_u_dir, shift_w=delta_w_dir, shift_eta=best_eta_fwd,
        ),
        mu_val_proc, "abelian_antonym_shift_fwd",
    )
    sent_arms["abelian_antonym_shift_bidir"], sent_vecs["abelian_antonym_shift_bidir"] = _eval_sent_arm(
        lambda ids: _embed_sentence_with_not_operator(
            ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"],
            not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent,
            shift_u=delta_u_dir, shift_w=delta_w_dir, shift_eta=best_eta_bidir,
        ),
        mu_val_proc, "abelian_antonym_shift_bidir",
    )

    # 20-draw averaged matched-rank random reflection null at sentence level!
    sr_df_l, sr_dr_l, sr_ds_l = [], [], []
    for i_r in range(20):
        E_pos = np.vstack([_embed_sentence_with_not_operator(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent, R_not_u=rand_u_list[i_r], R_not_w=rand_w_list[i_r]) for ids in s_pos_ids])
        E_np = np.vstack([_embed_sentence_with_not_operator(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent, R_not_u=rand_u_list[i_r], R_not_w=rand_w_list[i_r]) for ids in s_np_ids])
        E_ant = np.vstack([_embed_sentence_with_not_operator(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent, R_not_u=rand_u_list[i_r], R_not_w=rand_w_list[i_r]) for ids in s_ant_ids])
        E_na = np.vstack([_embed_sentence_with_not_operator(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent, R_not_u=rand_u_list[i_r], R_not_w=rand_w_list[i_r]) for ids in s_na_ids])
        E_syn = np.vstack([_embed_sentence_with_not_operator(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent, R_not_u=rand_u_list[i_r], R_not_w=rand_w_list[i_r]) for ids in s_syn_ids])
        Cp, Cnp, Ca, Cna, Cs = _center_unit(E_pos, mu_val_proc), _center_unit(E_np, mu_val_proc), _center_unit(E_ant, mu_val_proc), _center_unit(E_na, mu_val_proc), _center_unit(E_syn, mu_val_proc)
        sr_df_l.append(np.sum(Cnp * Ca, axis=1) - np.sum(Cp * Ca, axis=1))
        sr_dr_l.append(np.sum(Cna * Cp, axis=1) - np.sum(Ca * Cp, axis=1))
        sr_ds_l.append(np.sum(Cnp * Cs, axis=1) - np.sum(Cp * Cs, axis=1))
    sr_df = np.mean(np.vstack(sr_df_l), axis=0)
    sr_dr = np.mean(np.vstack(sr_dr_l), axis=0)
    sr_db = np.concatenate([sr_df, sr_dr])
    sr_ds = np.mean(np.vstack(sr_ds_l), axis=0)
    sent_arms["random_det_minus1_reflection_20draw"] = {
        "delta_cos_fwd_40": round(float(np.mean(sr_df)), 6),
        "frac_pos_fwd_40": round(float(np.mean(sr_df > 0.0)), 6),
        "delta_cos_rev_40": round(float(np.mean(sr_dr)), 6),
        "frac_pos_rev_40": round(float(np.mean(sr_dr > 0.0)), 6),
        "delta_cos_bidir_80": round(float(np.mean(sr_db)), 6),
        "frac_pos_bidir_80": round(float(np.mean(sr_db > 0.0)), 6),
        "delta_cos_to_syn_40": round(float(np.mean(sr_ds)), 6),
        "specificity_margin_40": round(float(np.mean(sr_df - sr_ds)), 6),
        "frac_spec_positive_40": round(float(np.mean((sr_df - sr_ds) > 0.0)), 6),
    }
    sent_vecs["random_det_minus1_reflection_20draw"] = {"d_fwd": sr_df, "d_rev": sr_dr, "d_bidir": sr_db, "d_syn": sr_ds, "spec": sr_df - sr_ds}
    print(
        f"  [B3 Sent {'rand_det_m1_20draw':<30}] bidir={sent_arms['random_det_minus1_reflection_20draw']['delta_cos_bidir_80']:+.4f} "
        f"spec={sent_arms['random_det_minus1_reflection_20draw']['specificity_margin_40']:+.4f}",
        flush=True,
    )

    # Frozen LLM sentence references (GPT-2 L12 & Qwen2.5-1.5B L14, CPU-only, val-centered!)
    for lname, hdict, li in [("gpt2_L12", gpt2_h, 12), ("qwen_L14", qwen_h, 14)]:
        mu_l = np.mean(hdict["val"][li], axis=0)
        Cp = _center_unit(hdict["b3_pos"][li], mu_l)
        Cnp = _center_unit(hdict["b3_not_pos"][li], mu_l)
        Cnnp = _center_unit(hdict["b3_not_not_pos"][li], mu_l)
        Ca = _center_unit(hdict["b3_ant"][li], mu_l)
        Cna = _center_unit(hdict["b3_not_ant"][li], mu_l)
        Cs = _center_unit(hdict["b3_syn"][li], mu_l)
        df = np.sum(Cnp * Ca, axis=1) - np.sum(Cp * Ca, axis=1)
        dr = np.sum(Cna * Cp, axis=1) - np.sum(Ca * Cp, axis=1)
        db = np.concatenate([df, dr])
        ds = np.sum(Cnp * Cs, axis=1) - np.sum(Cp * Cs, axis=1)
        sp = df - ds
        dn_err = float(np.max(np.linalg.norm(Cnnp - Cp, axis=1)))
        sent_arms[lname] = {
            "delta_cos_fwd_40": round(float(np.mean(df)), 6),
            "frac_pos_fwd_40": round(float(np.mean(df > 0.0)), 6),
            "delta_cos_rev_40": round(float(np.mean(dr)), 6),
            "frac_pos_rev_40": round(float(np.mean(dr > 0.0)), 6),
            "delta_cos_bidir_80": round(float(np.mean(db)), 6),
            "frac_pos_bidir_80": round(float(np.mean(db > 0.0)), 6),
            "delta_cos_to_syn_40": round(float(np.mean(ds)), 6),
            "specificity_margin_40": round(float(np.mean(sp)), 6),
            "frac_spec_positive_40": round(float(np.mean(sp > 0.0)), 6),
            "double_neg_sent_max_l2_err_40": round(dn_err, 6),
        }
        sent_vecs[lname] = {"d_fwd": df, "d_rev": dr, "d_bidir": db, "d_syn": ds, "spec": sp}
        print(
            f"  [B3 Sent {lname:<30}] bidir={sent_arms[lname]['delta_cos_bidir_80']:+.4f} (+%={sent_arms[lname]['frac_pos_bidir_80']*100:4.1f}%) "
            f"syn={sent_arms[lname]['delta_cos_to_syn_40']:+.4f} spec={sent_arms[lname]['specificity_margin_40']:+.4f} | dn_err={dn_err:.4f}",
            flush=True,
        )

    # Neutral-sentence specificity control: apply R_not to neutral nouns in neutral sentences
    # Check self-retention of neutral sentences vs polar sentences!
    neut_sents = [f"The report near the {w} was ready." for w in b3["neutral_nouns_40"]]
    neut_not_sents = [f"The report near the not {w} was ready." for w in b3["neutral_nouns_40"]]
    neut_ret_hero = []
    neut_ret_rand = []
    for s0, s1 in zip(neut_sents, neut_not_sents):
        id0 = gpt2_tok.encode(s0, add_special_tokens=False)
        id1 = gpt2_tok.encode(s1, add_special_tokens=False)
        v0 = _embed_sentence_with_not_operator(id0, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent, R_not_u=Ru_hero, R_not_w=Rw_hero)
        v1 = _embed_sentence_with_not_operator(id1, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent, R_not_u=Ru_hero, R_not_w=Rw_hero)
        c0 = _center_unit(v0[None, :], mu_val_proc)[0]
        neut_ret_hero.append(float(np.dot(c0, _center_unit(v1[None, :], mu_val_proc)[0])))
        r_vals = []
        for i_r in range(20):
            v1r = _embed_sentence_with_not_operator(id1, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], not_tok_id=not_tok_id, mode="gauge", alpha_gauge=alpha_sent, R_not_u=rand_u_list[i_r], R_not_w=rand_w_list[i_r])
            r_vals.append(float(np.dot(c0, _center_unit(v1r[None, :], mu_val_proc)[0])))
        neut_ret_rand.append(float(np.mean(r_vals)))

    # Frozen Holm-8 Confirmatory Contrasts (n_boot = 10,000!)
    h_key = "cc_procrustes_gauge_plus_R_not_hero"
    c_specs = [
        ("sent_bidir_vs_procrustes", sent_vecs[h_key]["d_bidir"], sent_vecs["cc_procrustes_gauge"]["d_bidir"]),
        ("sent_bidir_vs_rand_refl", sent_vecs[h_key]["d_bidir"], sent_vecs["random_det_minus1_reflection_20draw"]["d_bidir"]),
        ("sent_bidir_vs_abelian_shift", sent_vecs[h_key]["d_bidir"], sent_vecs["abelian_antonym_shift_fwd"]["d_bidir"]),
        ("sent_bidir_vs_gpt2_L12", sent_vecs[h_key]["d_bidir"], sent_vecs["gpt2_L12"]["d_bidir"]),
        ("sent_bidir_vs_qwen_L14", sent_vecs[h_key]["d_bidir"], sent_vecs["qwen_L14"]["d_bidir"]),
        ("sent_fwd_vs_rand_refl", sent_vecs[h_key]["d_fwd"], sent_vecs["random_det_minus1_reflection_20draw"]["d_fwd"]),
        ("sent_spec_margin_vs_rand_refl", sent_vecs[h_key]["spec"], sent_vecs["random_det_minus1_reflection_20draw"]["spec"]),
    ]
    raw_ps, tmp_c = [], []
    for cid, va, vb in c_specs:
        st = paired_bootstrap_ci(va, vb, n_boot=N_BOOT, seed=42)
        raw_ps.append(st["p_2s"])
        tmp_c.append((cid, st))

    # Contrast #8: Word-level Neutral-vs-Polar self-retention selectivity vs random reflection (2-sample bootstrap)
    rn_h, rp_h = word_vecs["R_not_hero"]["ret_neut"], word_vecs["R_not_hero"]["ret_polar"]
    rn_r, rp_r = word_vecs["random_det_minus1_reflection_20draw"]["ret_neut"], word_vecs["random_det_minus1_reflection_20draw"]["ret_polar"]
    diff_n = rn_h - rn_r  # (40,)
    diff_p = rp_h - rp_r  # (80,)
    obs_sel = float(np.mean(diff_n) - np.mean(diff_p))
    rng_b8 = np.random.default_rng(42)
    bn = np.mean(diff_n[rng_b8.integers(0, len(diff_n), size=(N_BOOT, len(diff_n)))], axis=1)
    bp = np.mean(diff_p[rng_b8.integers(0, len(diff_p), size=(N_BOOT, len(diff_p)))], axis=1)
    b_sel = bn - bp
    lo8, hi8 = np.percentile(b_sel, [2.5, 97.5])
    # Permutation test pooling neutral + polar word retention diffs under H0: no selectivity difference
    pooled_np = np.concatenate([diff_n, diff_p])
    n_n = len(diff_n)
    perm_stats = np.empty(N_BOOT, dtype=np.float64)
    for bi in range(N_BOOT):
        pm = rng_b8.permutation(pooled_np)
        perm_stats[bi] = abs(float(np.mean(pm[:n_n]) - np.mean(pm[n_n:])))
    p8 = float((1 + np.sum(perm_stats >= abs(obs_sel) - 1e-12)) / (N_BOOT + 1))
    st8 = {"delta": round(obs_sel, 6), "ci95_lo": round(float(lo8), 6), "ci95_hi": round(float(hi8), 6), "p_2s": round(p8, 6)}
    raw_ps.append(p8)
    tmp_c.append(("word_neutral_vs_polar_selectivity_vs_rand", st8))

    b3_contrasts = {}
    for (cid, st), ph in zip(tmp_c, holm_adjust(raw_ps)):
        st["p_holm8"] = round(float(ph), 6)
        b3_contrasts[cid] = st

    return {
        "algebraic_invariants": alg_inv,
        "val_20_calibration": {
            "reflection_k_sweep_bidir_delta": val_sweep,
            "shift_eta_sweep": val_eta_sweep,
            "best_eta_fwd": best_eta_fwd,
            "best_eta_bidir": best_eta_bidir,
        },
        "word_level_test40": word_arms,
        "sentence_level_test40": sent_arms,
        "neutral_sentence_control_40": {
            "mean_self_retention_hero": round(float(np.mean(neut_ret_hero)), 6),
            "mean_self_retention_rand_20draw": round(float(np.mean(neut_ret_rand)), 6),
        },
        "paired_contrasts_holm8": b3_contrasts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t_all = time.perf_counter()
    run_started_utc = datetime.now(timezone.utc).isoformat()
    print(f"[{run_started_utc}] === Track B Compositional Algebra Benchmark Suite v1.0.0 (CPU-Only) ===", flush=True)
    assert CPU_DEVICE.type == "cpu"

    # ---- PART B1 ----
    b1_res = run_part_b1()

    # ---- Load Frozen 50K Atlas, Train-Only Trigram Banks & Val Calibration ----
    print("\n--- Loading Frozen 50K CC_dirJW_p0.5 Atlas & Train-Only Trigram Banks ---", flush=True)
    cal = json.loads(CAL_JSON.read_text())
    hp = cal["locked_hyperparameters"]
    reg_lam_proc = float(hp["reg_lam_proc"])
    reg_lam_ridge = float(hp["reg_lam_ridge_fixed"])
    cs_cfg = hp["ridge_count_scaled_opt"]
    zp_cfg = hp["ridge_zero_prior_opt"]
    alpha_sent = float(hp["alpha_sent_unsupervised"])

    atlas = np.load(CACHE_DIR / "cc_dirjw_p05_80st_s911.npz")
    U64 = atlas["U_out"].astype(np.float64)
    W64 = atlas["W_in"].astype(np.float64)
    Z64 = atlas["Z_concat"].astype(np.float64)

    bank_uu = solve_full_bank_from_cached_stats(CACHE_DIR / "wt103_trigram_stats_k2000_uu.npz", reg_lam_proc, reg_lam_ridge, cs_cfg, zp_cfg)
    bank_ww = solve_full_bank_from_cached_stats(CACHE_DIR / "wt103_trigram_stats_k2000_ww.npz", reg_lam_proc, reg_lam_ridge, cs_cfg, zp_cfg)
    slot_map = bank_uu["tok_to_slot"]

    gpt2_tok = AutoTokenizer.from_pretrained(str(GPT2_SNAP), local_files_only=True)
    rel_tok_ids = {gpt2_tok.encode(" " + w, add_special_tokens=False)[0] for w in ("that", "who", "which", "whom")}

    toks_dict = torch.load(TOK_PATH, map_location="cpu", weights_only=False)
    val_all = toks_dict["val"].numpy().astype(np.int32)
    test_all = toks_dict["test"].numpy().astype(np.int32)
    del toks_dict

    wt_val_norm = _norm_alnum(gpt2_tok.decode(val_all.tolist()))
    wt_test_norm = _norm_alnum(gpt2_tok.decode(test_all.tolist()))
    hygiene = verify_track_b_probe_hygiene(gpt2_tok, U64, W64, wt_val_norm, wt_test_norm)
    assert hygiene["wikitext103_val_overlap_hits"] == 0 and hygiene["wikitext103_test_overlap_hits"] == 0
    print(f"Verified probe hygiene: {hygiene['n_unique_vocab_words_verified']} words 100% single-token/active, 0/0 WT103 overlap.", flush=True)

    # ---- Prepare WikiText-103 Val Compass (800 sents) & Post-1202 Test (400 sents / 33 articles) ----
    val_articles = group_split_into_wikipedia_articles(val_all, gpt2_tok)
    val_sents_raw, val_s_meta = extract_clean_sentences_from_articles(val_articles, gpt2_tok, n_want=800, stratified=True)
    val_texts = [s for s, _, _ in val_sents_raw]
    val_ids_list = [ids for _, ids, _ in val_sents_raw]
    val_art_ids = [a for _, _, a in val_sents_raw]

    test_articles = group_split_into_wikipedia_articles(test_all, gpt2_tok)
    fresh_articles = [a for a in test_articles if a["min_block"] >= 1203]
    test_sents_raw, test_s_meta = extract_clean_sentences_from_articles(
        fresh_articles, gpt2_tok, n_want=400, stratified=True, exclude_texts=set(val_texts),
    )
    test_texts = [s for s, _, _ in test_sents_raw]
    test_ids_list = [ids for _, ids, _ in test_sents_raw]
    test_art_ids = [a for _, _, a in test_sents_raw]
    test_rev_ids_list = [list(reversed(ids)) for ids in test_ids_list]
    test_rev_texts = [gpt2_tok.decode(ids) for ids in test_rev_ids_list]

    # ---- Strictly Val-Only Calibration of Fiber-Bundle Mixing lambda* & Pure-Bridge Threshold tau_pure ----
    # Split 800 val sentences article-disjointly into ~600 val_fit / ~200 val_select (ZERO LLMs, ZERO test probes!)
    uniq_val_arts = sorted(set(val_art_ids))
    sel_val_arts = set(uniq_val_arts[3::4])  # 15 of 60 val articles -> ~200 sentences
    vf_idx = [i for i, a in enumerate(val_art_ids) if a not in sel_val_arts]
    vs_idx = [i for i, a in enumerate(val_art_ids) if a in sel_val_arts]

    B_val_all = np.vstack([embed_sentence_coherence_capital(ids, Z64, mode="mean") for ids in val_ids_list])
    G_val_all = np.vstack([
        transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], alpha_gauge=alpha_sent, pool="mean")
        for ids in val_ids_list
    ])
    F_val_all = np.vstack([_fiber_residual(G_val_all[i], B_val_all[i]) for i in range(len(val_ids_list))])
    B_vs = B_val_all[vs_idx]
    val_sel_rev_ids = [list(reversed(val_ids_list[i])) for i in vs_idx]
    G_vs_rev = np.vstack([
        transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], alpha_gauge=alpha_sent, pool="mean")
        for ids in val_sel_rev_ids
    ])
    F_vs_rev = np.vstack([_fiber_residual(G_vs_rev[i], B_vs[i]) for i in range(len(vs_idx))])

    iu_vs = np.triu_indices(len(vs_idx), k=1)
    gram_B_vs = (B_vs @ B_vs.T)[iu_vs]
    lam_grid = [0.15, 0.25, 0.35, 0.50, 0.65]
    lam_sweep_log: Dict[str, Any] = {}
    lam_star, best_j_val = 0.35, -1e9
    for lam in lam_grid:
        E_vf = np.hstack([math.sqrt(1.0 - lam) * B_val_all[vf_idx], math.sqrt(lam) * F_val_all[vf_idx]])
        mu_vf = np.mean(E_vf, axis=0, keepdims=True)
        _, _, Vt_vf = np.linalg.svd(E_vf - mu_vf, full_matrices=False)
        P256 = Vt_vf[:256].T
        E_vs = np.hstack([math.sqrt(1.0 - lam) * B_vs, math.sqrt(lam) * F_val_all[vs_idx]])
        E_vs_rev = np.hstack([math.sqrt(1.0 - lam) * B_vs, math.sqrt(lam) * F_vs_rev])
        Z_vs = row_l2_normalize((E_vs - mu_vf) @ P256)
        Z_vs_r = row_l2_normalize((E_vs_rev - mu_vf) @ P256)
        gram_E = (Z_vs @ Z_vs.T)[iu_vs]
        c_base = float(np.corrcoef(gram_E, gram_B_vs)[0, 1])
        d_ord = float(np.mean(1.0 - np.sum(Z_vs * Z_vs_r, axis=1)))
        j_score = c_base * d_ord
        lam_sweep_log[str(lam)] = {"c_base_gram_corr": round(c_base, 6), "d_ord_fwd_rev_sep": round(d_ord, 6), "balance_product": round(j_score, 6)}
        if j_score > best_j_val:
            best_j_val = j_score
            lam_star = lam
    print(f"\n--- Val-Only Unsupervised Fiber-Bundle Sweep (600/200 article-disjoint val, ZERO LLM/probes) ---", flush=True)
    print(f"  Selected lam* = {lam_star} (balance={best_j_val:.6f}) | sweep={lam_sweep_log}", flush=True)

    # Calibrate tau_pure (90th percentile of max Delta E_NPD across non-relativizer val sentences)
    non_rel_max_gains = []
    for ids in val_ids_list:
        if any(t in rel_tok_ids for t in ids):
            continue
        L = len(ids)
        if L < 5:
            continue
        bg = max(_npd_bridge_gain(ids, i, j, U64, W64) for i in range(1, L - 3) for j in range(i + 2, min(L - 1, i + 6)))
        non_rel_max_gains.append(bg)
    tau_pure = float(np.quantile(non_rel_max_gains, 0.90))
    print(f"  Calibrated val-only tau_pure (90th pct non-rel val) = {tau_pure:.6f} (n={len(non_rel_max_gains)})", flush=True)

    # ---- Prepare Probes & Extract Frozen CPU-Only GPT-2 L12 + Qwen2.5-1.5B L14 Embeddings ----
    role_pairs_100 = build_role_swap_pairs_100()
    nested_pairs_60 = build_nested_clause_pairs_60()
    b3_data = build_b3_antonym_splits()
    ts_b3 = b3_data["test_sentences_40"]

    llm_groups = {
        "val": val_texts,
        "test": test_texts,
        "test_rev": test_rev_texts,
        "role_a": [p["a"] for p in role_pairs_100],
        "role_b": [p["b"] for p in role_pairs_100],
        "nest_a": [p["a"] for p in nested_pairs_60],
        "nest_b": [p["b"] for p in nested_pairs_60],
        "b3_pos": [x["s_pos"] for x in ts_b3],
        "b3_not_pos": [x["s_not_pos"] for x in ts_b3],
        "b3_not_not_pos": [x["s_not_not_pos"] for x in ts_b3],
        "b3_ant": [x["s_ant"] for x in ts_b3],
        "b3_not_ant": [x["s_not_ant"] for x in ts_b3],
        "b3_syn": [x["s_syn"] for x in ts_b3],
    }
    t_llm = time.perf_counter()
    print("\n--- Extracting Frozen CPU-Only GPT-2 L12 & Qwen2.5-1.5B L14 Spherical Embeddings ---", flush=True)
    gpt2_h, gpt2_nd = extract_llm_sentence_embeddings_cpu(llm_groups, GPT2_SNAP, [12], batch_size=32)
    print(f"  GPT-2 L12 CPU extraction complete in {time.perf_counter() - t_llm:.1f}s (norm diag={gpt2_nd[12]})", flush=True)
    t_q = time.perf_counter()
    qwen_h, qwen_nd = extract_llm_sentence_embeddings_cpu(llm_groups, QWEN_SNAP, [14], batch_size=16)
    print(f"  Qwen2.5-1.5B L14 CPU extraction complete in {time.perf_counter() - t_q:.1f}s (norm diag={qwen_nd[14]})", flush=True)

    # =========================================================================
    # PART B2-(i): LLM-Aligned Representation & Broad Retrieval Evaluation
    # =========================================================================
    t_b2i = time.perf_counter()
    print("\n=== PART B2-(i): Real-English Fiber-Bundle + NPD Clause Folding (LLM-Aligned & Broad Retrieval) ===", flush=True)
    role_a_ids = [gpt2_tok.encode(p["a"], add_special_tokens=False) for p in role_pairs_100]
    role_b_ids = [gpt2_tok.encode(p["b"], add_special_tokens=False) for p in role_pairs_100]
    nest_a_ids = [gpt2_tok.encode(p["a"], add_special_tokens=False) for p in nested_pairs_60]
    nest_b_ids = [gpt2_tok.encode(p["b"], add_special_tokens=False) for p in nested_pairs_60]

    def _embed_b2i(ids_list: List[List[int]], comp: str) -> np.ndarray:
        if comp == "cc_mean":
            return np.vstack([embed_sentence_coherence_capital(ids, Z64, mode="mean") for ids in ids_list])
        if comp == "cc_ordered_uv_unif":
            return np.vstack([embed_sentence_coherence_capital(ids, Z64, U_out=U64, W_in=W64, mode="ordered_uv_phase") for ids in ids_list])
        if comp == "cc_identity_recurrent":
            return np.vstack([transport_sentence_bidirectional_gauge(ids, U64, W64, None, None, None, alpha_gauge=alpha_sent, pool="mean", identity_mode=True) for ids in ids_list])
        if comp == "cc_procrustes_gauge":
            return np.vstack([transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], alpha_gauge=alpha_sent, pool="mean") for ids in ids_list])
        if comp == "cc_fiber_bundle_base_plus_gauge":
            rows = []
            for ids in ids_list:
                B = embed_sentence_coherence_capital(ids, Z64, mode="mean")
                G = transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"], alpha_gauge=alpha_sent, pool="mean")
                F = _fiber_residual(G, B)
                rows.append(row_l2_normalize(np.concatenate([math.sqrt(1.0 - lam_star) * B, math.sqrt(lam_star) * F])))
            return np.vstack(rows)
        if comp == "cc_fiber_bundle_base_plus_identity":
            rows = []
            for ids in ids_list:
                B = embed_sentence_coherence_capital(ids, Z64, mode="mean")
                G = transport_sentence_bidirectional_gauge(ids, U64, W64, None, None, None, alpha_gauge=alpha_sent, pool="mean", identity_mode=True)
                F = _fiber_residual(G, B)
                rows.append(row_l2_normalize(np.concatenate([math.sqrt(1.0 - lam_star) * B, math.sqrt(lam_star) * F])))
            return np.vstack(rows)
        if comp == "cc_fiber_bundle_base_plus_perm_null":
            rows = []
            for ids in ids_list:
                B = embed_sentence_coherence_capital(ids, Z64, mode="mean")
                G = transport_sentence_bidirectional_gauge(ids, U64, W64, slot_map, bank_uu["R_perm"], bank_ww["R_perm"], alpha_gauge=alpha_sent, pool="mean")
                F = _fiber_residual(G, B)
                rows.append(row_l2_normalize(np.concatenate([math.sqrt(1.0 - lam_star) * B, math.sqrt(lam_star) * F])))
            return np.vstack(rows)
        if comp == "cc_npd_rel_bridge_folded":
            return np.vstack([
                _compose_npd_folded_sentence(
                    ids, U64, W64, Z64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"],
                    alpha_gauge=alpha_sent, lam_fiber=lam_star, rel_token_ids=rel_tok_ids, tau_gain=-0.10,
                )[0]
                for ids in ids_list
            ])
        if comp == "cc_npd_pure_bridge_folded":
            return np.vstack([
                _compose_npd_folded_sentence(
                    ids, U64, W64, Z64, slot_map, bank_uu["R_proc"], bank_ww["R_proc"],
                    alpha_gauge=alpha_sent, lam_fiber=lam_star, rel_token_ids=None, tau_gain=tau_pure,
                )[0]
                for ids in ids_list
            ])
        raise ValueError(comp)

    b2i_composers = [
        "cc_mean", "cc_ordered_uv_unif", "cc_identity_recurrent", "cc_procrustes_gauge",
        "cc_fiber_bundle_base_plus_gauge", "cc_fiber_bundle_base_plus_identity",
        "cc_fiber_bundle_base_plus_perm_null", "cc_npd_rel_bridge_folded", "cc_npd_pure_bridge_folded",
    ]
    b2i_arms: Dict[str, Any] = {}
    b2i_vecs: Dict[str, Dict[str, np.ndarray]] = {}

    for comp in b2i_composers:
        E_val = _embed_b2i(val_ids_list, comp)
        E_test = _embed_b2i(test_ids_list, comp)
        E_rev = _embed_b2i(test_rev_ids_list, comp)
        E_ra, E_rb = _embed_b2i(role_a_ids, comp), _embed_b2i(role_b_ids, comp)
        E_na, E_nb = _embed_b2i(nest_a_ids, comp), _embed_b2i(nest_b_ids, comp)

        g12_s, g12_t1, g12_t10, g12_mrr, ch_g12 = eval_procrustes_retrieval(E_val, E_test, gpt2_h["val"][12], gpt2_h["test"][12], d_proj=256)
        q14_s, q14_t1, q14_t10, q14_mrr, ch_q14 = eval_procrustes_retrieval(E_val, E_test, qwen_h["val"][14], qwen_h["test"][14], d_proj=256)

        def _proj_pair(ch, H_v, Sa, Sb, Ha, Hb):
            ms = np.mean(row_l2_normalize(ch.transform_source(row_l2_normalize(E_val))), axis=0)
            mt = np.mean(row_l2_normalize(ch.project_target(H_v)), axis=0)
            pa = row_l2_normalize(row_l2_normalize(ch.transform_source(row_l2_normalize(Sa))) - ms)
            pb = row_l2_normalize(row_l2_normalize(ch.transform_source(row_l2_normalize(Sb))) - ms)
            ta = row_l2_normalize(row_l2_normalize(ch.project_target(Ha)) - mt)
            tb = row_l2_normalize(row_l2_normalize(ch.project_target(Hb)) - mt)
            return pa, pb, ta, tb

        # Forward-vs-reversed on Post-1202
        pa_g, pb_g, ta_g, tb_g = _proj_pair(ch_g12, gpt2_h["val"][12], E_test, E_rev, gpt2_h["test"][12], gpt2_h["test_rev"][12])
        pa_q, pb_q, ta_q, tb_q = _proj_pair(ch_q14, qwen_h["val"][14], E_test, E_rev, qwen_h["test"][14], qwen_h["test_rev"][14])
        ord_g12_sr = eval_2x2_shift_removed(pa_g, pb_g, ta_g, tb_g)
        ord_q14_sr = eval_2x2_shift_removed(pa_q, pb_q, ta_q, tb_q)

        # Role-100 (4 x 25 canonical strata)
        rpa_g, rpb_g, rta_g, rtb_g = _proj_pair(ch_g12, gpt2_h["val"][12], E_ra, E_rb, gpt2_h["role_a"][12], gpt2_h["role_b"][12])
        rpa_q, rpb_q, rta_q, rtb_q = _proj_pair(ch_q14, qwen_h["val"][14], E_ra, E_rb, qwen_h["role_a"][14], qwen_h["role_b"][14])
        r_g12_raw, r_q14_raw = eval_2x2_match(rpa_g, rpb_g, rta_g, rtb_g), eval_2x2_match(rpa_q, rpb_q, rta_q, rtb_q)
        r_g12_sr, r_q14_sr = np.empty(100), np.empty(100)
        for s_i in range(4):
            lo, hi = s_i * 25, (s_i + 1) * 25
            r_g12_sr[lo:hi] = eval_2x2_shift_removed(rpa_g[lo:hi], rpb_g[lo:hi], rta_g[lo:hi], rtb_g[lo:hi])
            r_q14_sr[lo:hi] = eval_2x2_shift_removed(rpa_q[lo:hi], rpb_q[lo:hi], rta_q[lo:hi], rtb_q[lo:hi])

        # Nested-60 (3 x 20 canonical exact-BOW strata)
        npa_g, npb_g, nta_g, ntb_g = _proj_pair(ch_g12, gpt2_h["val"][12], E_na, E_nb, gpt2_h["nest_a"][12], gpt2_h["nest_b"][12])
        npa_q, npb_q, nta_q, ntb_q = _proj_pair(ch_q14, qwen_h["val"][14], E_na, E_nb, qwen_h["nest_a"][14], qwen_h["nest_b"][14])
        n_g12_raw, n_q14_raw = eval_2x2_match(npa_g, npb_g, nta_g, ntb_g), eval_2x2_match(npa_q, npb_q, nta_q, ntb_q)
        n_g12_sr, n_q14_sr = np.empty(60), np.empty(60)
        nest_strata = {}
        for s_i, s_name in enumerate(["embedded_src_orc_20", "matrix_subj_obj_swap_20", "depth2_nested_rc_20"]):
            lo, hi = s_i * 20, (s_i + 1) * 20
            n_g12_sr[lo:hi] = eval_2x2_shift_removed(npa_g[lo:hi], npb_g[lo:hi], nta_g[lo:hi], ntb_g[lo:hi])
            n_q14_sr[lo:hi] = eval_2x2_shift_removed(npa_q[lo:hi], npb_q[lo:hi], nta_q[lo:hi], ntb_q[lo:hi])
            nest_strata[s_name] = {
                "raw_g12": round(float(np.mean(n_g12_raw[lo:hi])), 6),
                "sr_g12": round(float(np.mean(n_g12_sr[lo:hi])), 6),
                "raw_q14": round(float(np.mean(n_q14_raw[lo:hi])), 6),
                "sr_q14": round(float(np.mean(n_q14_sr[lo:hi])), 6),
            }

        b2i_arms[comp] = {
            "ambient_dim": int(E_val.shape[1]),
            "compass_d_proj": 256,
            "wt103_post1202_gpt2_L12": g12_s,
            "wt103_post1202_qwen_L14": q14_s,
            "wt103_order_sr_g12": round(float(np.mean(ord_g12_sr)), 6),
            "wt103_order_sr_q14": round(float(np.mean(ord_q14_sr)), 6),
            "role100_raw_g12": round(float(np.mean(r_g12_raw)), 6),
            "role100_sr_g12": round(float(np.mean(r_g12_sr)), 6),
            "role100_raw_q14": round(float(np.mean(r_q14_raw)), 6),
            "role100_sr_q14": round(float(np.mean(r_q14_sr)), 6),
            "role100_src_orc25_sr_g12": round(float(np.mean(r_g12_sr[75:100])), 6),
            "role100_src_orc25_sr_q14": round(float(np.mean(r_q14_sr[75:100])), 6),
            "nested60_raw_g12": round(float(np.mean(n_g12_raw)), 6),
            "nested60_sr_g12": round(float(np.mean(n_g12_sr)), 6),
            "nested60_raw_q14": round(float(np.mean(n_q14_raw)), 6),
            "nested60_sr_q14": round(float(np.mean(n_q14_sr)), 6),
            "nested60_by_stratum": nest_strata,
        }
        b2i_vecs[comp] = {
            "g12_t1": g12_t1, "g12_mrr": g12_mrr, "q14_t1": q14_t1, "q14_mrr": q14_mrr,
            "ord_g12_sr": ord_g12_sr, "ord_q14_sr": ord_q14_sr,
            "r_g12_sr": r_g12_sr, "r_q14_sr": r_q14_sr, "n_g12_sr": n_g12_sr, "n_q14_sr": n_q14_sr,
        }
        print(
            f"  [B2i {comp:<36}] G12 T1={g12_s['top1']*100:5.2f}% Q14 T1={q14_s['top1']*100:5.2f}% OrdSR={np.mean(ord_g12_sr)*100:4.1f}/{np.mean(ord_q14_sr)*100:4.1f}% | "
            f"R100 SR={np.mean(r_g12_sr)*100:4.1f}/{np.mean(r_q14_sr)*100:4.1f}% | N60 SR={np.mean(n_g12_sr)*100:4.1f}/{np.mean(n_q14_sr)*100:4.1f}%",
            flush=True,
        )

    # Family B2i-Retrieval (Holm-4, 33-article clustered bootstrap): Fiber-Bundle vs flat Procrustes
    ret_specs = [
        ("fb_vs_proc_g12_top1", "cc_fiber_bundle_base_plus_gauge", "cc_procrustes_gauge", "g12_t1"),
        ("fb_vs_proc_g12_mrr", "cc_fiber_bundle_base_plus_gauge", "cc_procrustes_gauge", "g12_mrr"),
        ("fb_vs_proc_q14_top1", "cc_fiber_bundle_base_plus_gauge", "cc_procrustes_gauge", "q14_t1"),
        ("fb_vs_proc_q14_mrr", "cc_fiber_bundle_base_plus_gauge", "cc_procrustes_gauge", "q14_mrr"),
    ]
    r_ps, r_tmp = [], []
    for cid, ca, cb, mk in ret_specs:
        st = cluster_paired_bootstrap_ci(b2i_vecs[ca][mk], b2i_vecs[cb][mk], test_art_ids, n_boot=N_BOOT, seed=42)
        r_ps.append(st["p_2s"]); r_tmp.append((cid, st))
    b2i_ret_contrasts = {}
    for (cid, st), ph in zip(r_tmp, holm_adjust(r_ps)):
        st["p_holm4"] = round(float(ph), 6)
        b2i_ret_contrasts[cid] = st

    # Family B2i-Probes (Holm-8, paired bootstrap on canonical per-stratum SR 2x2)
    pr_specs = [
        ("role100_g12_sr_fb_vs_proc", "cc_fiber_bundle_base_plus_gauge", "cc_procrustes_gauge", "r_g12_sr"),
        ("role100_q14_sr_fb_vs_proc", "cc_fiber_bundle_base_plus_gauge", "cc_procrustes_gauge", "r_q14_sr"),
        ("role100_g12_sr_fb_vs_mean", "cc_fiber_bundle_base_plus_gauge", "cc_mean", "r_g12_sr"),
        ("role100_q14_sr_fb_vs_mean", "cc_fiber_bundle_base_plus_gauge", "cc_mean", "r_q14_sr"),
        ("nest60_g12_sr_npd_vs_proc", "cc_npd_rel_bridge_folded", "cc_procrustes_gauge", "n_g12_sr"),
        ("nest60_q14_sr_npd_vs_proc", "cc_npd_rel_bridge_folded", "cc_procrustes_gauge", "n_q14_sr"),
        ("nest60_g12_sr_npd_vs_mean", "cc_npd_rel_bridge_folded", "cc_mean", "n_g12_sr"),
        ("nest60_q14_sr_npd_vs_mean", "cc_npd_rel_bridge_folded", "cc_mean", "n_q14_sr"),
    ]
    p_ps, p_tmp = [], []
    for cid, ca, cb, mk in pr_specs:
        st = paired_bootstrap_ci(b2i_vecs[ca][mk], b2i_vecs[cb][mk], n_boot=N_BOOT, seed=42)
        p_ps.append(st["p_2s"]); p_tmp.append((cid, st))
    b2i_probe_contrasts = {}
    for (cid, st), ph in zip(p_tmp, holm_adjust(p_ps)):
        st["p_holm8"] = round(float(ph), 6)
        b2i_probe_contrasts[cid] = st

    b2i_res = {
        "val_calibration": {
            "val_fit_n": len(vf_idx),
            "val_select_n": len(vs_idx),
            "lam_star": lam_star,
            "lam_sweep": lam_sweep_log,
            "tau_pure_90pct": round(tau_pure, 6),
            "tau_rel_locked": -0.10,
        },
        "llm_norm_diagnostics_cpu": {"gpt2_L12": gpt2_nd[12], "qwen_L14": qwen_nd[14]},
        "val_meta": val_s_meta,
        "post1202_test_meta": test_s_meta,
        "arms": b2i_arms,
        "paired_contrasts_retrieval_holm4": b2i_ret_contrasts,
        "paired_contrasts_probes_holm8": b2i_probe_contrasts,
        "elapsed_s": round(time.perf_counter() - t_b2i, 2),
    }

    # =========================================================================
    # PART B2-(ii): Intrinsic Zero-LLM Role-Binding Readout
    # =========================================================================
    b2ii_res = run_part_b2_intrinsic_role_binding(
        gpt2_tok, U64, W64, Z64, slot_map, bank_uu, bank_ww, alpha_sent, lam_star, rel_tok_ids, tau_pure, nested_pairs_60,
    )

    # =========================================================================
    # PART B3: Analytical Signed Reflection Operator R_not in O(128) (det=-1)
    # =========================================================================
    b3_res = run_part_b3(
        gpt2_tok, U64, W64, Z64, slot_map, bank_uu, bank_ww, alpha_sent, val_ids_list, gpt2_h, qwen_h,
    )

    run_finished_utc = datetime.now(timezone.utc).isoformat()
    results = {
        "version": "track_b_compositional_algebra_1.0.0",
        "device_enforced": str(CPU_DEVICE),
        "run_started_utc": run_started_utc,
        "run_finished_utc": run_finished_utc,
        "provenance": {
            "preregistration_sha256": sha256_file(PREREG_MD),
            "track_b_probes_sha256": sha256_file(ROOT / "track_b_probes.py"),
            "organ4_probes_sha256": sha256_file(ROOT / "organ4_compositional_probes.py"),
            "bench_track_b_sha256": sha256_file(Path(__file__).resolve()),
            "procrustes_gauge_sha256": sha256_file(PLATONIC_ROOT / "zero_nn" / "procrustes_gauge.py"),
            "val_calibration_sha256": sha256_file(CAL_JSON),
            "atlas_cache_sha256": sha256_file(CACHE_DIR / "cc_dirjw_p05_80st_s911.npz"),
            "trigram_uu_cache_sha256": sha256_file(CACHE_DIR / "wt103_trigram_stats_k2000_uu.npz"),
            "trigram_ww_cache_sha256": sha256_file(CACHE_DIR / "wt103_trigram_stats_k2000_ww.npz"),
        },
        "probe_hygiene": hygiene,
        "part_b1_non_commutativity_closure": b1_res,
        "part_b2_i_llm_aligned_fiber_bundle_npd": b2i_res,
        "part_b2_ii_intrinsic_zero_llm_role_binding": b2ii_res,
        "part_b3_signed_reflection_polarity_inversion": b3_res,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[{run_finished_utc}] === TRACK B SUITE COMPLETE in {results['total_elapsed_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()

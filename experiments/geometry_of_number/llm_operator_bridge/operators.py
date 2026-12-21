"""Pure analytical arithmetic operator geometry, affine Weyl non-commutativity,
so(k) Lie-algebra commutant rigidity, nonlinear digit-pair control Q_dec_pair10,
and cross-model operator conjugation alignment for Experiment R-J3.

ZERO neural networks, ZERO trained probes, ZERO weight updates.
All train/test operator evaluations fit confound regression, top-k PCA, internal
operators A_op, and cross-model rotations Q strictly on training indices ONLY.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy.linalg import orthogonal_procrustes

from experiments.geometry_of_number.llm_prime_microscope.geometry import (
    ZERO_RESIDUAL_REL_TOL,
    build_decimal_basis,
    is_perfect_square,
    is_prime,
    loo_centroid_auroc_from_gram,
    residualize,
    residualize_train_only,
    top_k_pca_gram,
    unit_rows,
)

OP_FUNCS: Dict[str, Callable[[int], int]] = {
    "+1": lambda v: v + 1,
    "+2": lambda v: v + 2,
    "+10": lambda v: v + 10,
    "x2": lambda v: 2 * v,
    "x3": lambda v: 3 * v,
}


def build_decimal_pair10_basis(ns: np.ndarray, tok_lens: np.ndarray | None = None) -> np.ndarray:
    """Nonlinear last-two-digit pair confound basis Q_dec_pair10 (N x r).

    Strictly contains Q_dec (and Q_ext) PLUS all 100 ordered tens-and-ones pair indicators
    1_{(d1 == a) & (d0 == b)} and [d0*d1, d1*d2, d0*d2, log(n)].
    Algebraically annihilates EVERY function of (d1, d0) — including `n mod 4`, `n mod 2`,
    `n mod 5`, `n mod 20`, `n mod 25`, `n mod 50`, `n mod 100` — to ~1e-15 while leaving
    `mod 8`, `mod 7/11/13`, and `coprime-30` primality intact.
    On 201..999 with constant token length: exact rank = 120 (679 free dimensions).
    """
    Q_dec = build_decimal_basis(ns, tok_lens)
    n_arr = np.asarray(ns, dtype=np.int64)
    d2 = (n_arr // 100) % 10
    d1 = (n_arr // 10) % 10
    d0 = n_arr % 10
    d2f = d2.astype(np.float64)
    d1f = d1.astype(np.float64)
    d0f = d0.astype(np.float64)
    nf = n_arr.astype(np.float64)

    cols: List[np.ndarray] = []
    for a in range(10):
        for b in range(10):
            cols.append(((d1 == a) & (d0 == b)).astype(np.float64))
    cols.extend([d0f * d1f, d1f * d2f, d0f * d2f, np.log(nf)])
    extra = np.column_stack(cols)

    extra_perp = extra - Q_dec @ (Q_dec.T @ extra)
    col_norms = np.linalg.norm(extra_perp, axis=0, keepdims=True)
    keep = col_norms[0] > 1e-10
    if not np.any(keep):
        return Q_dec
    E = extra_perp[:, keep] / col_norms[:, keep]
    U_e, s_e, _ = np.linalg.svd(E, full_matrices=False)
    r_e = int(np.sum(s_e > 1e-10 * s_e[0]))
    if r_e == 0:
        return Q_dec
    Q_tail = U_e[:, :r_e]
    # Classical re-orthogonalization pass against Q_dec for ~1e-15 orthonormality
    Q_tail = Q_tail - Q_dec @ (Q_dec.T @ Q_tail)
    Q_tail, _ = np.linalg.qr(Q_tail, mode="reduced")
    return np.hstack([Q_dec, Q_tail])


def extract_op_pairs(ns: np.ndarray, op_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return local index arrays (src, dst) within `ns` where both n and op(n) lie in `ns`."""
    fn = OP_FUNCS[op_name]
    pos = {int(v): i for i, v in enumerate(ns)}
    src: List[int] = []
    dst: List[int] = []
    for i, v in enumerate(ns):
        tv = fn(int(v))
        if tv in pos:
            src.append(i)
            dst.append(pos[tv])
    return np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)


def fit_ridge_operator(X_src: np.ndarray, X_dst: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Fit row-vector linear operator A in R^{k x k} minimizing ||X_src A - X_dst||_F^2 + lam ||A||_F^2."""
    k = X_src.shape[1]
    return np.linalg.solve(X_src.T @ X_src + float(lam) * np.eye(k, dtype=np.float64), X_src.T @ X_dst)


def fit_ortho_operator(X_src: np.ndarray, X_dst: np.ndarray) -> np.ndarray:
    """Fit row-vector orthogonal operator U in O(k) minimizing ||X_src U - X_dst||_F^2."""
    U, _ = orthogonal_procrustes(X_src, X_dst)
    return U


def fit_model_operators(
    Z: np.ndarray,
    ns: np.ndarray,
    op_names: Sequence[str],
    lam: float = 1.0,
    kind: str = "ridge",
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Fit internal model operators strictly from pairs (n, op(n)) inside `(Z, ns)`."""
    ops: Dict[str, np.ndarray] = {}
    counts: Dict[str, int] = {}
    for name in op_names:
        src, dst = extract_op_pairs(ns, name)
        counts[name] = int(len(src))
        if len(src) < 4:
            raise ValueError(f"Insufficient training pairs ({len(src)}) for operator '{name}'")
        if kind == "ridge":
            ops[name] = fit_ridge_operator(Z[src], Z[dst], lam=lam)
        elif kind == "ortho":
            ops[name] = fit_ortho_operator(Z[src], Z[dst])
        else:
            raise ValueError(f"Unknown operator kind: {kind}")
    return ops, counts


def rel_commutator_norm(A: np.ndarray, B: np.ndarray) -> float:
    """Scale-invariant relative commutator norm ||AB - BA||_F / (||A||_F ||B||_F)."""
    denom = max(float(np.linalg.norm(A) * np.linalg.norm(B)), 1e-12)
    return float(np.linalg.norm(A @ B - B @ A) / denom)


def so_commutant_min_sv(mats: Sequence[np.ndarray]) -> Tuple[float, np.ndarray]:
    """Minimum singular value of the linear commutator map Omega in so(k) |-> ([Omega, M_g])_g.

    Measures continuous Lie-algebra rotation freedom remaining after fixing operator set `mats`.
    For any single U in O(k) (even k), min_sv = 0 identically (continuous torus); for commuting
    operators, min_sv stays small; for non-commuting Weyl generators {+1, x2} / {+1, x3},
    min_sv jumps sharply (continuous rotation collapse).
    """
    k = mats[0].shape[0]
    basis: List[np.ndarray] = []
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for i in range(k):
        for j in range(i + 1, k):
            E = np.zeros((k, k), dtype=np.float64)
            E[i, j] = inv_sqrt2
            E[j, i] = -inv_sqrt2
            basis.append(E)
    cols: List[np.ndarray] = []
    for E in basis:
        parts = [(E @ M - M @ E).ravel() for M in mats]
        cols.append(np.concatenate(parts))
    L = np.column_stack(cols)
    sv = np.linalg.svd(L, compute_uv=False)
    return float(sv[-1]), sv


def build_vertex_disjoint_weyl_split(ns: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int, int, int]]]:
    """Deterministic 100%-vertex-disjoint train/test split for 201..999 affine Weyl pentuples.

    Test vertices:  S_te = [400..499] U [800..998]  (299 integers, 99 complete 5-vertex pentuples
                    {n, n+1, 2n, 2n+1, 2n+2} for n in 400..498).
    Train vertices: S_tr = [201..399] U [500..799] U {999}  (500 integers; 0 overlap with S_te;
                    497 '+1', 495 '+2', 479 '+10', 150 'x2', and 67 'x3' train-to-train pairs
                    including 333 -> 999).
    Returns `(tr_idx, te_idx, te_pentuple_local_indices)` where each pentuple tuple contains
    local indices inside `te_idx` for `(n, n+1, 2n, 2n+1, 2n+2)`.
    """
    n_arr = np.asarray(ns, dtype=np.int64)
    is_te = ((n_arr >= 400) & (n_arr <= 499)) | ((n_arr >= 800) & (n_arr <= 998))
    tr_idx = np.where(~is_te)[0]
    te_idx = np.where(is_te)[0]
    te_ns = n_arr[te_idx]
    te_pos = {int(v): i for i, v in enumerate(te_ns)}
    pentuples: List[Tuple[int, int, int, int, int]] = []
    for n in range(400, 499):
        verts = (n, n + 1, 2 * n, 2 * n + 1, 2 * n + 2)
        if all(v in te_pos for v in verts):
            pentuples.append(tuple(te_pos[v] for v in verts))  # type: ignore[arg-type]
    return tr_idx, te_idx, pentuples


def eval_single_model_operator_geometry(
    X: np.ndarray,
    ns: np.ndarray,
    k: int = 16,
    lam: float = 1.0,
    Q_basis: np.ndarray | None = None,
    n_perm: int = 2000,
    seed: int = 0,
) -> Dict[str, object]:
    """Zero-leakage single-model arithmetic operator geometry, affine Weyl clash, carry vs
    non-carry +1 generalization, and so(k) Lie-algebra commutant rigidity on the 100%
    vertex-disjoint confirmatory split.
    """
    tr_idx, te_idx, te_pents = build_vertex_disjoint_weyl_split(ns)
    if Q_basis is not None:
        X_tr, X_te = residualize_train_only(X, Q_basis, tr_idx, te_idx)
    else:
        X_tr, X_te = X[tr_idx], X[te_idx]

    mu = X_tr.mean(axis=0, keepdims=True)
    Z_tr, Z_te = top_k_pca_gram(X_tr - mu, X_te - mu, k)
    Z_tr = unit_rows(Z_tr)
    Z_te = unit_rows(Z_te)
    ns_tr = ns[tr_idx]
    ns_te = ns[te_idx]

    op_names = ("+1", "+2", "+10", "x2", "x3")
    ridge_ops, tr_counts = fit_model_operators(Z_tr, ns_tr, op_names, lam=lam, kind="ridge")
    ortho_ops, _ = fit_model_operators(Z_tr, ns_tr, op_names, lam=lam, kind="ortho")

    rng = np.random.default_rng(seed)

    # Precompute index tables on S_tr and S_te for the unified whole-vertex refitting null
    # (preserves all shared-vertex arithmetic edges AND refits ridge operators from scratch
    # on every permutation, eliminating both shared-vertex and fixed-operator inflation!).
    tr_edge_idx = {name: extract_op_pairs(ns_tr, name) for name in ("+1", "+2", "+10", "x2")}
    te_edge_idx = {name: extract_op_pairs(ns_te, name) for name in ("+1", "+2", "+10", "x2")}
    idx_n = np.array([p[0] for p in te_pents], dtype=np.int64)
    idx_2np1 = np.array([p[3] for p in te_pents], dtype=np.int64)
    idx_2np2 = np.array([p[4] for p in te_pents], dtype=np.int64)
    disj_mask = np.array([(int(ns_te[p[0]]) % 2) == 0 for p in te_pents], dtype=bool)
    n_tr_v = len(tr_idx)
    n_te_v = len(te_idx)

    # 1. Observed held-out operator predictions (strictly unseen te->te pairs + carry vs non-carry +1)
    obs_op_cos: Dict[str, float] = {}
    held_ops: Dict[str, Dict[str, object]] = {}
    for name in ("+1", "+2", "+10", "x2"):
        src, dst = te_edge_idx[name]
        pred_r = unit_rows(Z_te[src] @ ridge_ops[name])
        pred_o = unit_rows(Z_te[src] @ ortho_ops[name])
        cos_r_vec = np.sum(pred_r * Z_te[dst], axis=1)
        cos_o_vec = np.sum(pred_o * Z_te[dst], axis=1)
        cos_r = float(np.mean(cos_r_vec))
        cos_o = float(np.mean(cos_o_vec))
        obs_op_cos[name] = cos_r

        entry: Dict[str, object] = {
            "n_train_pairs": int(tr_counts[name]),
            "n_test_pairs": int(len(src)),
            "ridge_held_cos": cos_r,
            "ortho_held_cos": cos_o,
            "shuf_mean_cos": 0.0,
            "p_perm": 1.0,
        }
        if name == "+1":
            src_ns = ns_te[src]
            carry = (src_ns % 10) == 9
            entry["n_carry_test"] = int(np.sum(carry))
            entry["n_noncarry_test"] = int(np.sum(~carry))
            entry["carry_ridge_cos"] = float(np.mean(cos_r_vec[carry]))
            entry["noncarry_ridge_cos"] = float(np.mean(cos_r_vec[~carry]))
            entry["carry_ortho_cos"] = float(np.mean(cos_o_vec[carry]))
            entry["noncarry_ortho_cos"] = float(np.mean(cos_o_vec[~carry]))
        held_ops[name] = entry

    # 2. Observed Affine Weyl Clash on all 99 unseen 5-vertex pentuples (+ 50 disjoint even subset)
    #    Row-vector order: +1 then x2 is x_n @ A_+1 @ A_x2 (maps n -> 2n+2);
    #    x2 then +1 is x_n @ A_x2 @ A_+1 (maps n -> 2n+1);
    #    x2 then +1 twice is x_n @ A_x2 @ A_+1 @ A_+1 (maps n -> 2n+2).
    weyl_results: Dict[str, Dict[str, object]] = {}
    for label, ops_dict in (("ridge", ridge_ops), ("ortho", ortho_ops)):
        Ap1 = ops_dict["+1"]
        Ax2 = ops_dict["x2"]
        A_p1_x2 = Ap1 @ Ax2
        A_x2_p1 = Ax2 @ Ap1
        A_x2_p1_p1 = Ax2 @ Ap1 @ Ap1

        zn = Z_te[idx_n]
        z_2np1 = Z_te[idx_2np1]
        z_2np2 = Z_te[idx_2np2]

        v_p1_x2 = unit_rows(zn @ A_p1_x2)
        v_x2_p1 = unit_rows(zn @ A_x2_p1)
        v_x2_p1_p1 = unit_rows(zn @ A_x2_p1_p1)

        cos_weyl_vec = np.sum(v_p1_x2 * v_x2_p1_p1, axis=1)
        cos_naive_vec = np.sum(v_p1_x2 * v_x2_p1, axis=1)
        clash_diff_vec = cos_weyl_vec - cos_naive_vec

        hit_2np2_vec = np.sum(v_p1_x2 * z_2np2, axis=1)
        hit_2np1_vec = np.sum(v_p1_x2 * z_2np1, axis=1)
        target_diff_vec = hit_2np2_vec - hit_2np1_vec

        mat_weyl_err = float(np.linalg.norm(A_p1_x2 - A_x2_p1_p1) / max(np.linalg.norm(A_p1_x2), 1e-12))
        mat_comm_err = float(np.linalg.norm(A_p1_x2 - A_x2_p1) / max(np.linalg.norm(A_p1_x2), 1e-12))

        weyl_results[label] = {
            "n_pentuples": int(len(te_pents)),
            "n_disjoint_pentuples": int(np.sum(disj_mask)),
            "cos_weyl_identity": float(np.mean(cos_weyl_vec)),
            "cos_naive_comm": float(np.mean(cos_naive_vec)),
            "weyl_minus_naive": float(np.mean(clash_diff_vec)),
            "weyl_minus_naive_disjoint": float(np.mean(clash_diff_vec[disj_mask])),
            "p_weyl_vs_naive": 1.0,
            "p_weyl_vs_naive_disjoint": 1.0,
            "hit_2np2_cos": float(np.mean(hit_2np2_vec)),
            "hit_2np1_cos": float(np.mean(hit_2np1_vec)),
            "target_2np2_minus_2np1": float(np.mean(target_diff_vec)),
            "target_2np2_minus_2np1_disjoint": float(np.mean(target_diff_vec[disj_mask])),
            "p_target_2np2_vs_2np1": 1.0,
            "p_target_2np2_vs_2np1_disjoint": 1.0,
            "mat_weyl_rel_err": mat_weyl_err,
            "mat_comm_rel_err": mat_comm_err,
            "mat_weyl_lt_comm": bool(mat_weyl_err < mat_comm_err),
            "clash_diff_vec": clash_diff_vec,
            "target_diff_vec": target_diff_vec,
        }

    # 2b. Unified within-split whole-vertex permutation null with full ridge operator refitting
    #     (simultaneously calibrates held-out +1/+2/+10/x2 cosines, Weyl clash, and target hit!)
    obs_clash_r = float(weyl_results["ridge"]["weyl_minus_naive"])
    obs_clash_disj_r = float(weyl_results["ridge"]["weyl_minus_naive_disjoint"])
    obs_tgt_r = float(weyl_results["ridge"]["target_2np2_minus_2np1"])
    obs_tgt_disj_r = float(weyl_results["ridge"]["target_2np2_minus_2np1_disjoint"])

    ge_ops = {name: 0 for name in ("+1", "+2", "+10", "x2")}
    sum_ops = {name: 0.0 for name in ("+1", "+2", "+10", "x2")}
    ge_clash = 0
    ge_clash_disj = 0
    ge_tgt = 0
    ge_tgt_disj = 0
    k_eye = float(lam) * np.eye(Z_tr.shape[1], dtype=np.float64)

    for _ in range(n_perm):
        ptr = rng.permutation(n_tr_v)
        pte = rng.permutation(n_te_v)
        Ztr_p = Z_tr[ptr]
        Zte_p = Z_te[pte]

        ops_p: Dict[str, np.ndarray] = {}
        for name in ("+1", "+2", "+10", "x2"):
            s_tr, d_tr = tr_edge_idx[name]
            Xs = Ztr_p[s_tr]
            A_b = np.linalg.solve(Xs.T @ Xs + k_eye, Xs.T @ Ztr_p[d_tr])
            ops_p[name] = A_b
            s_te, d_te = te_edge_idx[name]
            c_b = float(np.mean(np.sum(unit_rows(Zte_p[s_te] @ A_b) * Zte_p[d_te], axis=1)))
            sum_ops[name] += c_b
            if c_b >= obs_op_cos[name] - 1e-15:
                ge_ops[name] += 1

        Ap1_b = ops_p["+1"]
        Ax2_b = ops_p["x2"]
        zn_b = Zte_p[idx_n]
        v_p1x2_b = unit_rows(zn_b @ (Ap1_b @ Ax2_b))
        v_x2p1_b = unit_rows(zn_b @ (Ax2_b @ Ap1_b))
        v_x2p1p1_b = unit_rows(zn_b @ (Ax2_b @ Ap1_b @ Ap1_b))

        cl_vec_b = np.sum(v_p1x2_b * v_x2p1p1_b, axis=1) - np.sum(v_p1x2_b * v_x2p1_b, axis=1)
        tg_vec_b = np.sum(v_p1x2_b * Zte_p[idx_2np2], axis=1) - np.sum(v_p1x2_b * Zte_p[idx_2np1], axis=1)
        if float(np.mean(cl_vec_b)) >= obs_clash_r - 1e-15:
            ge_clash += 1
        if float(np.mean(cl_vec_b[disj_mask])) >= obs_clash_disj_r - 1e-15:
            ge_clash_disj += 1
        if float(np.mean(tg_vec_b)) >= obs_tgt_r - 1e-15:
            ge_tgt += 1
        if float(np.mean(tg_vec_b[disj_mask])) >= obs_tgt_disj_r - 1e-15:
            ge_tgt_disj += 1

    for name in ("+1", "+2", "+10", "x2"):
        held_ops[name]["shuf_mean_cos"] = float(sum_ops[name] / max(n_perm, 1))
        held_ops[name]["p_perm"] = float((ge_ops[name] + 1) / (n_perm + 1))

    weyl_results["ridge"]["p_weyl_vs_naive"] = float((ge_clash + 1) / (n_perm + 1))
    weyl_results["ridge"]["p_weyl_vs_naive_disjoint"] = float((ge_clash_disj + 1) / (n_perm + 1))
    weyl_results["ridge"]["p_target_2np2_vs_2np1"] = float((ge_tgt + 1) / (n_perm + 1))
    weyl_results["ridge"]["p_target_2np2_vs_2np1_disjoint"] = float((ge_tgt_disj + 1) / (n_perm + 1))

    # 3. Commuting shifts {+1,+2}, {+1,+10} vs Non-Commuting Weyl {+1,x2}, {+1,x3}:
    #    relative commutator norms AND so(k) tangent-space commutant rigidity
    comm_ridge = {
        "[+1,+2]": rel_commutator_norm(ridge_ops["+1"], ridge_ops["+2"]),
        "[+1,+10]": rel_commutator_norm(ridge_ops["+1"], ridge_ops["+10"]),
        "[+1,x2]": rel_commutator_norm(ridge_ops["+1"], ridge_ops["x2"]),
        "[+1,x3]": rel_commutator_norm(ridge_ops["+1"], ridge_ops["x3"]),
    }
    comm_ortho = {
        "[+1,+2]": rel_commutator_norm(ortho_ops["+1"], ortho_ops["+2"]),
        "[+1,+10]": rel_commutator_norm(ortho_ops["+1"], ortho_ops["+10"]),
        "[+1,x2]": rel_commutator_norm(ortho_ops["+1"], ortho_ops["x2"]),
        "[+1,x3]": rel_commutator_norm(ortho_ops["+1"], ortho_ops["x3"]),
    }
    sv_single, _ = so_commutant_min_sv([ortho_ops["+1"]])
    sv_p1_p2, _ = so_commutant_min_sv([ortho_ops["+1"], ortho_ops["+2"]])
    sv_p1_p10, _ = so_commutant_min_sv([ortho_ops["+1"], ortho_ops["+10"]])
    sv_p1_x2, _ = so_commutant_min_sv([ortho_ops["+1"], ortho_ops["x2"]])
    sv_p1_x3, _ = so_commutant_min_sv([ortho_ops["+1"], ortho_ops["x3"]])
    sv_p1_x2_x3, _ = so_commutant_min_sv([ortho_ops["+1"], ortho_ops["x2"], ortho_ops["x3"]])

    max_comm_norm = max(comm_ridge["[+1,+2]"], comm_ridge["[+1,+10]"])
    min_weyl_norm = min(comm_ridge["[+1,x2]"], comm_ridge["[+1,x3]"])
    max_comm_sv = max(sv_p1_p2, sv_p1_p10)
    min_weyl_sv = min(sv_p1_x2, sv_p1_x3)

    return {
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "k_dim": int(Z_tr.shape[1]),
        "held_ops": held_ops,
        "weyl": weyl_results,
        "commutator_ridge": comm_ridge,
        "commutator_ortho": comm_ortho,
        "weyl_vs_comm_norm_ratio": float(min_weyl_norm / max(max_comm_norm, 1e-12)),
        "so_commutant_min_sv": {
            "single_+1": sv_single,
            "comm_+1_+2": sv_p1_p2,
            "comm_+1_+10": sv_p1_p10,
            "weyl_+1_x2": sv_p1_x2,
            "weyl_+1_x3": sv_p1_x3,
            "weyl_+1_x2_x3": sv_p1_x2_x3,
        },
        "so_weyl_vs_comm_ratio": float(min_weyl_sv / max(max_comm_sv, 1e-12)),
    }


def eval_cross_model_operator_conjugation(
    XA: np.ndarray,
    XB: np.ndarray,
    ns: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    k: int = 16,
    lam: float = 1.0,
    Q_A: np.ndarray | None = None,
    Q_B: np.ndarray | None = None,
    op_names: Sequence[str] = ("+1", "x2"),
    n_shuf: int = 2000,
    seed: int = 0,
) -> Dict[str, object]:
    """Zero-leakage cross-model operator conjugation alignment Q^T A_op^(A) Q vs A_op^(B)
    and held-out cross-model transported-operator cosine, with design-aware `n_shuf`
    training-pairing permutation test.
    """
    if Q_A is not None:
        XA_tr, XA_te = residualize_train_only(XA, Q_A, tr_idx, te_idx)
    else:
        XA_tr, XA_te = XA[tr_idx], XA[te_idx]
    if Q_B is not None:
        XB_tr, XB_te = residualize_train_only(XB, Q_B, tr_idx, te_idx)
    else:
        XB_tr, XB_te = XB[tr_idx], XB[te_idx]

    muA = XA_tr.mean(axis=0, keepdims=True)
    muB = XB_tr.mean(axis=0, keepdims=True)
    ZA_tr, ZA_te = top_k_pca_gram(XA_tr - muA, XA_te - muA, k)
    ZB_tr, ZB_te = top_k_pca_gram(XB_tr - muB, XB_te - muB, k)
    kk = min(ZA_tr.shape[1], ZB_tr.shape[1])
    ZA_tr, ZA_te = unit_rows(ZA_tr[:, :kk]), unit_rows(ZA_te[:, :kk])
    ZB_tr, ZB_te = unit_rows(ZB_tr[:, :kk]), unit_rows(ZB_te[:, :kk])

    ns_tr = ns[tr_idx]
    ns_te = ns[te_idx]
    ops_A, tr_counts = fit_model_operators(ZA_tr, ns_tr, op_names, lam=lam, kind="ridge")
    ops_B, _ = fit_model_operators(ZB_tr, ns_tr, op_names, lam=lam, kind="ridge")

    Q_rot, _ = orthogonal_procrustes(ZA_tr, ZB_tr)
    point_held_cos = float(np.mean(np.sum((ZA_te @ Q_rot) * ZB_te, axis=1)))

    # Precompute permutation rotations once for all operators (fast, exact, design-aware!)
    rng = np.random.default_rng(seed)
    n_tr = len(tr_idx)
    Q_perms = np.empty((n_shuf, kk, kk), dtype=np.float64)
    for b in range(n_shuf):
        perm = rng.permutation(n_tr)
        C = ZA_tr[perm].T @ ZB_tr
        U, _, Vt = np.linalg.svd(C)
        Q_perms[b] = U @ Vt

    op_report: Dict[str, Dict[str, object]] = {}
    for name in op_names:
        A = ops_A[name]
        B = ops_B[name]
        denom = max(float(np.linalg.norm(A) * np.linalg.norm(B)), 1e-12)
        conj_obs = float(np.sum((Q_rot.T @ A @ Q_rot) * B) / denom)

        # Exact vectorized permutation null over all n_shuf refitted rotations:
        # (Q_b^T A Q_b)_{i,l} = sum_{j,k} Q_b[j,i] A[j,k] Q_b[k,l]
        conj_perms = np.einsum("bji,jk,bkl,il->b", Q_perms, A, Q_perms, B) / denom
        p_conj = float((int(np.sum(conj_perms >= conj_obs - 1e-15)) + 1) / (n_shuf + 1))

        # Held-out cross-model transported-operator cosine on strictly unseen te->te pairs
        src, dst = extract_op_pairs(ns_te, name)
        pred_A_op = unit_rows(ZA_te[src] @ A)
        tgt_B = ZB_te[dst]
        trans_obs = float(np.mean(np.sum((pred_A_op @ Q_rot) * tgt_B, axis=1)))
        M_te_op = (pred_A_op.T @ tgt_B) / float(len(src))
        trans_perms = np.einsum("bij,ij->b", Q_perms, M_te_op)
        p_trans = float((int(np.sum(trans_perms >= trans_obs - 1e-15)) + 1) / (n_shuf + 1))

        op_report[name] = {
            "n_train_pairs": int(tr_counts[name]),
            "n_test_pairs": int(len(src)),
            "conj_cos": conj_obs,
            "conj_shuf_mean": float(np.mean(conj_perms)),
            "conj_shuf_max": float(np.max(conj_perms)),
            "p_conj_perm": p_conj,
            "held_transport_cos": trans_obs,
            "held_transport_shuf_mean": float(np.mean(trans_perms)),
            "p_held_transport_perm": p_trans,
        }

    return {
        "k_dim": int(kk),
        "point_held_cos": point_held_cos,
        "operators": op_report,
    }


def eval_gate3_freedman_lane(
    X: np.ndarray,
    Q_basis: np.ndarray,
    ns: np.ndarray,
    moduli: Tuple[int, ...] = (4, 7, 8, 11, 12, 13),
    beta_infonce: float = 8.0,
    n_perm: int = 3000,
    seed: int = 0,
    zero_rel_tol: float = ZERO_RESIDUAL_REL_TOL,
) -> Dict[str, object]:
    """Freedman-Lane re-projected residual permutation evaluator for Gate 3 (Q_dec_pair10).

    Explicit null hypothesis (H_0): conditional on the decimal-pair design subspace Q_basis,
    the residual rows E = (I - Q Q^T) X are exchangeable across integer identities.
    For every permutation pi in S_N, permutes E -> Pi E and RE-PROJECTS onto the orthogonal
    complement Y^{(pi)} = (I - Q Q^T) (Pi E) before centering, unit-normalizing, and scoring
    both subharmonic multiple clustering and coprime-to-30 wave-sieve LOO AUROC / InfoNCE
    density. Preserves the exact decimal-design Gram dependence induced by P_perp = I - Q Q^T,
    eliminating post-projection anti-conservative bias on pure noise and pure-spelling + noise.

    Uses the exact spectral square root E_red (N x r, r <= N - rank(Q)) of G_E = E E^T so
    every Gram inner product and re-projected residual norm matches full-ambient re-projection
    to floating-point precision (~1e-14).
    """
    N = X.shape[0]
    E = residualize(X, Q_basis)
    rel_norm = float(np.linalg.norm(E) / max(float(np.linalg.norm(X)), 1e-12))

    cop_idx = [i for i, n in enumerate(ns) if math.gcd(int(n), 30) == 1 and int(n) >= 7]
    p_idx = [i for i in cop_idx if is_prime(int(ns[i]))]
    c_idx = [i for i in cop_idx if not is_prime(int(ns[i]))]
    c_sq = [i for i in c_idx if is_perfect_square(int(ns[i]))]
    c_nsq = [i for i in c_idx if i not in c_sq]
    if len(p_idx) < 3 or len(c_nsq) < 3:
        raise ValueError("Insufficient coprime-to-30 primes or non-square composites.")

    is_ann = bool(rel_norm <= zero_rel_tol)
    if is_ann:
        return {
            "rel_residual_norm": rel_norm,
            "zero_signal_annihilated": True,
            "subharmonic": {
                str(m): {
                    "n_mult": int(np.sum((ns % m) == 0)),
                    "same": 0.0,
                    "cross": 0.0,
                    "diff": 0.0,
                    "p_perm": 1.0,
                    "zero_signal_annihilated": True,
                }
                for m in moduli
            },
            "cop30": {
                "n_cop30_total": len(cop_idx),
                "n_cop30_primes": len(p_idx),
                "n_cop30_composites": len(c_idx),
                "n_cop30_nonsq_composites": len(c_nsq),
                "n_cop30_squares": len(c_sq),
                "n_perm": int(n_perm),
                "zero_signal_annihilated": True,
                "auroc_all": 0.5,
                "p_auroc_all": 1.0,
                "auroc_nonsq": 0.5,
                "p_auroc_nonsq": 1.0,
                "loo_acc": 0.5,
                "loo_acc_nonsq": 0.5,
                "pp_minus_pc": 0.0,
                "cc_minus_pc": 0.0,
                "infonce_dens_primes": 0.0,
                "infonce_dens_composites": 0.0,
                "infonce_dens_diff_c_minus_p": 0.0,
                "p_iso_primes_lower": 1.0,
                "p_iso_two_sided": 1.0,
            },
        }

    # Exact spectral square root of residual Gram matrix G_E = E @ E.T
    G_E = E @ E.T
    G_E = 0.5 * (G_E + G_E.T)
    evals, evecs = np.linalg.eigh(G_E)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    keep = evals > 1e-12 * max(float(evals[0]), 1e-12)
    U = evecs[:, keep].copy()
    for j in range(U.shape[1]):
        idx_max = int(np.argmax(np.abs(U[:, j])))
        if U[idx_max, j] < 0.0:
            U[:, j] *= -1.0
    E_red = U * np.sqrt(evals[keep])[None, :]

    masks = [((ns % m) == 0) for m in moduli]
    k_ms = [int(np.sum(msk)) for msk in masks]
    cop_arr = np.array(cop_idx, dtype=np.int64)
    n_cop = len(cop_arr)
    cop_cols = np.arange(n_cop, dtype=np.int64)
    p_set = set(p_idx)
    sq_set = set(c_sq)
    pos_mask_all = np.array([i in p_set for i in cop_idx], dtype=bool)
    nsq_in_cop = np.array([j for j, i in enumerate(cop_idx) if i not in sq_set], dtype=np.int64)
    pos_mask_nsq = np.array([cop_idx[int(j)] in p_set for j in nsq_in_cop], dtype=bool)
    p_in_cop = np.where(pos_mask_all)[0]
    c_in_cop = np.where(~pos_mask_all)[0]
    denom_nm1 = float(max(N - 1, 1))

    def score_Y(Y: np.ndarray, full_detail: bool = False):
        Yc = Y - Y.mean(axis=0, keepdims=True)
        Yu = unit_rows(Yc)
        tot = Yu.sum(axis=0)
        mod_stats: List[Tuple[float, float, float]] = []
        for msk, km in zip(masks, k_ms):
            if km < 2 or km >= N - 1:
                mod_stats.append((0.0, 0.0, 0.0))
                continue
            sm = Yu[msk].sum(axis=0)
            same = (float(sm @ sm) - float(km)) / float(km * (km - 1))
            cross = float(sm @ (tot - sm)) / float(km * (N - km))
            mod_stats.append((same, cross, same - cross))

        Y_cop = Yu[cop_arr]
        G_cop = Y_cop @ Y_cop.T
        _, auc_all, acc_all = loo_centroid_auroc_from_gram(G_cop, pos_mask_all)
        G_nsq = G_cop[np.ix_(nsq_in_cop, nsq_in_cop)]
        _, auc_nsq, acc_nsq = loo_centroid_auroc_from_gram(G_nsq, pos_mask_nsq)

        # Exact log-sum-exp InfoNCE density over all N-1 other integers for every cop30 item
        S_all_cop = Yu @ Y_cop.T
        S_all_cop[cop_arr, cop_cols] = -1e9
        col_max = np.max(S_all_cop, axis=0, keepdims=True)
        exp_s = np.exp(beta_infonce * (S_all_cop - col_max))
        exp_s[cop_arr, cop_cols] = 0.0
        dens_cop = (np.log(np.sum(exp_s, axis=0) / denom_nm1) / beta_infonce) + col_max[0]
        mean_p = float(np.mean(dens_cop[pos_mask_all]))
        mean_c = float(np.mean(dens_cop[~pos_mask_all]))
        iso_diff = mean_c - mean_p

        if not full_detail:
            return mod_stats, auc_all, auc_nsq, iso_diff

        G_nan = G_cop.copy()
        np.fill_diagonal(G_nan, np.nan)
        pp = float(np.nanmean(G_nan[np.ix_(p_in_cop, p_in_cop)]))
        cc = float(np.nanmean(G_nan[np.ix_(c_in_cop, c_in_cop)]))
        pc = float(np.nanmean(G_nan[np.ix_(p_in_cop, c_in_cop)]))
        return mod_stats, auc_all, acc_all, auc_nsq, acc_nsq, mean_p, mean_c, iso_diff, pp - pc, cc - pc

    obs_mods, obs_auc_all, obs_acc_all, obs_auc_nsq, obs_acc_nsq, obs_mp, obs_mc, obs_iso, pp_pc, cc_pc = score_Y(
        E_red, full_detail=True
    )

    rng = np.random.default_rng(seed)
    ge_mod = [0] * len(moduli)
    ge_auc_all = 0
    ge_auc_nsq = 0
    ge_iso_one = 0
    ge_iso_two = 0
    abs_iso = abs(obs_iso)

    for _ in range(n_perm):
        pi = rng.permutation(N)
        Ep = E_red[pi]
        # Freedman-Lane re-projection: Y^{(pi)} = (I - Q Q^T) (Pi E)
        Yp = Ep - Q_basis @ (Q_basis.T @ Ep)
        p_mods, p_auc_all, p_auc_nsq, p_iso = score_Y(Yp, full_detail=False)
        for j in range(len(moduli)):
            if p_mods[j][2] >= obs_mods[j][2] - 1e-15:
                ge_mod[j] += 1
        if p_auc_all >= obs_auc_all - 1e-15:
            ge_auc_all += 1
        if p_auc_nsq >= obs_auc_nsq - 1e-15:
            ge_auc_nsq += 1
        if p_iso >= obs_iso - 1e-15:
            ge_iso_one += 1
        if abs(p_iso) >= abs_iso - 1e-15:
            ge_iso_two += 1

    sub_out: Dict[str, Dict[str, object]] = {}
    for j, m in enumerate(moduli):
        same_o, cross_o, diff_o = obs_mods[j]
        sub_out[str(m)] = {
            "n_mult": k_ms[j],
            "same": same_o,
            "cross": cross_o,
            "diff": diff_o,
            "p_perm": float((ge_mod[j] + 1) / (n_perm + 1)) if n_perm > 0 else 1.0,
            "zero_signal_annihilated": False,
        }

    return {
        "rel_residual_norm": rel_norm,
        "zero_signal_annihilated": False,
        "subharmonic": sub_out,
        "cop30": {
            "n_cop30_total": len(cop_idx),
            "n_cop30_primes": len(p_idx),
            "n_cop30_composites": len(c_idx),
            "n_cop30_nonsq_composites": len(c_nsq),
            "n_cop30_squares": len(c_sq),
            "n_perm": int(n_perm),
            "zero_signal_annihilated": False,
            "auroc_all": obs_auc_all,
            "p_auroc_all": float((ge_auc_all + 1) / (n_perm + 1)) if n_perm > 0 else 1.0,
            "auroc_nonsq": obs_auc_nsq,
            "p_auroc_nonsq": float((ge_auc_nsq + 1) / (n_perm + 1)) if n_perm > 0 else 1.0,
            "loo_acc": obs_acc_all,
            "loo_acc_nonsq": obs_acc_nsq,
            "pp_minus_pc": pp_pc,
            "cc_minus_pc": cc_pc,
            "infonce_dens_primes": obs_mp,
            "infonce_dens_composites": obs_mc,
            "infonce_dens_diff_c_minus_p": obs_iso,
            "p_iso_primes_lower": float((ge_iso_one + 1) / (n_perm + 1)) if n_perm > 0 else 1.0,
            "p_iso_two_sided": float((ge_iso_two + 1) / (n_perm + 1)) if n_perm > 0 else 1.0,
        },
    }

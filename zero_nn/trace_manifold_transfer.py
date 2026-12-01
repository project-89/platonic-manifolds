"""
Wave 16-C / EXP-NEXT-12 Analytical Zero-NN Black-Box Trace Manifold Transfer Module.

Implements the pure NumPy/SciPy geometric primitives corresponding to the five
machine-checked Rung-0 theorems in `Foundation/Rung0_Substrate/TraceManifoldTransferAndAnchorGeometry.lean`:
  1. Adaptive-EMA spike variance-bias diagnostics (Theorem 1)
  2. Context-anchored local affine reflection + random-projector floor decomposition (Theorem 2)
  3. Base-sector-conditioned orthogonal Procrustes step banks vs global K=1 & Abelian SO(2)^{d/2} (Theorems 3 & 5b)
  4. Multi-attractor competing-basin shifted-Goldilocks contrastive relaxation (Theorem 4)
  5. O(d)-invariant dual-teacher Gram separability & D-optimal Sherman-Morrison prompt querying (Theorem 5a & 5c)

Zero neural networks, zero backpropagation, zero autograd, zero SGD, zero white-box teacher weights.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from .living_manifold import select_max_surprise_subset
from .nematic_lohe import row_l2_normalize
from .procrustes_gauge import (
    fit_abelian_torus_u1,
    fit_procrustes_orthogonal,
    fit_ridge_linear_operator,
    max_orthogonality_error,
    max_pairwise_commutator,
    real_schur_torus_basis,
)
from .sparse_coherence_capital import solve_sparse_directed_coherence_capital
from .wave14_continuous_fiber import (
    apply_affine_reflection,
    contrastive_basin_energy,
    contrastive_spherical_relaxation,
    spectral_fiber_dimensions,
)


def _polar_orth_canonical(M: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """
    Canonical orthogonal polar factor of M in R^{D x D} that leaves the zero-singular-value
    nullspace aligned as close to I_D as possible (eliminating arbitrary LAPACK nullspace
    rotations while preserving exact machine-precision orthogonality and active-subspace fit).
    """
    M64 = np.asarray(M, dtype=np.float64)
    D = M64.shape[0]
    U, S, Vt = np.linalg.svd(M64, full_matrices=True)
    if S.size == 0 or S[0] <= 1e-15:
        return np.eye(D, dtype=np.float64)
    r = int(np.sum(S > tol * S[0]))
    if r >= D:
        return U @ Vt
    U_r, Vt_r = U[:, :r], Vt[:r, :]
    U_p, V_p = U[:, r:], Vt[r:, :].T
    Wu, _, Wvt = np.linalg.svd(U_p.T @ V_p, full_matrices=False)
    return U_r @ Vt_r + U_p @ (Wu @ Wvt) @ V_p.T


def _deterministic_kmeans_sphere(
    X: np.ndarray,
    n_clusters: int,
    n_iter: int = 25,
    seed: int = 12002,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic spherical k-means++ clustering on unit vectors (pure NumPy float64)."""
    X_u = row_l2_normalize(np.asarray(X, dtype=np.float64))
    N, D = X_u.shape
    K = max(1, min(int(n_clusters), N))
    if K == 1:
        c = np.mean(X_u, axis=0, keepdims=True)
        nrm = float(np.linalg.norm(c))
        c = c / nrm if nrm > 1e-12 else np.eye(1, D, dtype=np.float64)
        return c, np.zeros(N, dtype=np.int64)

    rng = np.random.default_rng(seed)
    centroids = np.zeros((K, D), dtype=np.float64)
    first = int(rng.integers(0, N))
    centroids[0] = X_u[first]
    min_dist = np.maximum(0.0, 1.0 - X_u @ centroids[0])
    for k in range(1, K):
        probs = min_dist ** 2
        s = float(np.sum(probs))
        if s <= 1e-15:
            idx = int(rng.integers(0, N))
        else:
            probs = probs / s
            idx = int(rng.choice(N, p=probs))
        centroids[k] = X_u[idx]
        d_new = np.maximum(0.0, 1.0 - X_u @ centroids[k])
        min_dist = np.minimum(min_dist, d_new)

    labels = np.zeros(N, dtype=np.int64)
    for _ in range(n_iter):
        sims = X_u @ centroids.T
        new_labels = np.argmax(sims, axis=1).astype(np.int64)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(K):
            mask = labels == k
            if np.any(mask):
                ck = np.mean(X_u[mask], axis=0)
                nrm = float(np.linalg.norm(ck))
                if nrm > 1e-12:
                    centroids[k] = ck / nrm
    return centroids, labels


def build_trace_coherence_capital_manifold(
    token_seqs: Sequence[Sequence[int]],
    dim: int = 64,
    window: int = 4,
    p: float = 1.0,
    n_steps: int = 60,
    seed: int = 12001,
    min_count: int = 2,
    max_vocab: int = 512,
) -> Dict[str, Any]:
    """
    Build a directed Jordan-Wielandt Coherence Capital manifold (U, V) on S^{dim-1}
    strictly from raw black-box token sequences (zero neural networks, zero SVD).

    Returns active original token IDs, embeddings (U, V), concatenated Z = [U, V]/sqrt(2),
    and spectral shape invariants (d_eff = PR, d_total, spectral decay exponent, directed asymmetry).
    """
    counts: Dict[int, int] = {}
    for seq in token_seqs:
        for tid in seq:
            it = int(tid)
            counts[it] = counts.get(it, 0) + 1

    # Deterministic frequency-ordered active vocabulary (tie-break by token id)
    active_items = sorted(
        [(tid, cnt) for tid, cnt in counts.items() if cnt >= min_count],
        key=lambda kv: (-kv[1], kv[0]),
    )[:max_vocab]
    active_ids = np.array([tid for tid, _ in active_items], dtype=np.int64)
    n_v = len(active_ids)
    if n_v < 4:
        raise ValueError(f"Insufficient active vocabulary ({n_v} < 4) for trace manifold.")
    id_to_local = {int(tid): i for i, tid in enumerate(active_ids)}

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for seq in token_seqs:
        loc = [id_to_local[int(t)] for t in seq if int(t) in id_to_local]
        L = len(loc)
        for i in range(L):
            u_i = loc[i]
            hi = min(L, i + 1 + window)
            for j in range(i + 1, hi):
                v_j = loc[j]
                if u_i == v_j:
                    continue
                rows.append(u_i)
                cols.append(v_j)
                vals.append(1.0 / float(j - i))

    A_dir = sparse.coo_matrix((vals, (rows, cols)), shape=(n_v, n_v), dtype=np.float64).tocsr()
    # Positive shifted log-PMI-like degree-normalized directed coupling (strictly non-negative)
    row_deg = np.maximum(np.asarray(A_dir.sum(axis=1)).ravel(), 1e-12)
    col_deg = np.maximum(np.asarray(A_dir.sum(axis=0)).ravel(), 1e-12)
    A_coo = A_dir.tocoo()
    norm_vals = np.log1p(A_coo.data / np.sqrt(row_deg[A_coo.row] * col_deg[A_coo.col]) * float(n_v))
    K_dir = sparse.coo_matrix((norm_vals, (A_coo.row, A_coo.col)), shape=(n_v, n_v), dtype=np.float64).tocsr()

    d_use = int(dim)
    if d_use < 4 or d_use % 2 != 0:
        raise ValueError(f"dim must be an even integer >= 4, got {d_use}")
    _, bath = solve_sparse_directed_coherence_capital(
        K_dir,
        dim=d_use,
        p=float(p),
        steps=int(n_steps),
        seed=int(seed),
        dtype=np.float64,
    )
    U = row_l2_normalize(np.asarray(bath.U_out, dtype=np.float64))
    V = row_l2_normalize(np.asarray(bath.W_in, dtype=np.float64))
    inv_s2 = 1.0 / np.sqrt(2.0)
    Z = np.hstack([U * inv_s2, V * inv_s2])

    spec_U = spectral_fiber_dimensions(U)
    spec_V = spectral_fiber_dimensions(V)
    # Spectral decay exponent via log-log slope of top half eigenvalues of U^T U
    svals = np.linalg.svd(U, compute_uv=False)
    eigs = np.maximum(svals ** 2, 1e-15)
    k_fit = min(len(eigs), max(2, min(len(eigs) // 2, 32)))
    if k_fit >= 2:
        xs = np.log(np.arange(1, k_fit + 1, dtype=np.float64))
        ys = np.log(eigs[:k_fit])
        slope, _ = np.polyfit(xs, ys, 1)
        decay_exp = float(-slope)
    else:
        decay_exp = 0.0

    UV = U @ V.T
    asym_num = float(np.linalg.norm(UV - UV.T, ord="fro"))
    asym_den = max(float(np.linalg.norm(UV, ord="fro")), 1e-12)
    directed_asym = asym_num / asym_den

    return {
        "active_token_ids": active_ids,
        "U": U,
        "V": V,
        "Z": Z,
        "dim": d_use,
        "d_eff_U": float(spec_U["d_eff"]),
        "d_total_U": float(spec_U["d_total"]),
        "d_eff_V": float(spec_V["d_eff"]),
        "spectral_decay_exp": decay_exp,
        "directed_asymmetry": float(directed_asym),
        "n_active_vocab": n_v,
        "n_edges": int(K_dir.nnz),
    }


def o_d_invariant_gram_distance(
    Z_a: np.ndarray,
    Z_b: np.ndarray,
) -> Dict[str, float]:
    """
    Exact O(d)-invariant Gram distance and rigid orthogonal Procrustes alignment
    between two shared-vocabulary manifolds Z_a, Z_b in R^{N x D} (Wave 16-C Theorem 5a).

    Verifies the theorem's quantitative lower bound:
      ||Z_a Z_a^T - Z_b Z_b^T||_F <= (||Z_a||_F + ||Z_b||_F) * ||Z_a Q* - Z_b||_F.
    """
    A = np.asarray(Z_a, dtype=np.float64)
    B = np.asarray(Z_b, dtype=np.float64)
    if A.shape != B.shape:
        raise ValueError(f"Shape mismatch: {A.shape} vs {B.shape}")
    N = A.shape[0]
    G_a = A @ A.T
    G_b = B @ B.T
    gram_frob = float(np.linalg.norm(G_a - G_b, ord="fro"))
    gram_dist_norm = gram_frob / float(max(N, 1))

    # Optimal orthogonal Procrustes Q* maximizing tr(Q^T A^T B)
    Q_opt = fit_procrustes_orthogonal(A.T @ B)
    proc_frob = float(np.linalg.norm(A @ Q_opt - B, ord="fro"))
    proc_rms = proc_frob / float(np.sqrt(max(N, 1)))
    norm_sum = float(np.linalg.norm(A, ord="fro") + np.linalg.norm(B, ord="fro"))
    thm5a_lb = gram_frob / max(norm_sum, 1e-12)
    return {
        "n_shared": int(N),
        "gram_frob": gram_frob,
        "gram_dist_per_node": gram_dist_norm,
        "procrustes_frob": proc_frob,
        "procrustes_rms": proc_rms,
        "thm5a_frob_lower_bound": thm5a_lb,
        "thm5a_bound_holds": bool(proc_frob + 1e-10 >= thm5a_lb),
    }


def fit_sector_step_procrustes_bank(
    Z_prev: np.ndarray,
    Z_next: np.ndarray,
    move_ids: np.ndarray,
    n_moves: int,
    n_sectors: int = 2,
    shrink_lambda: float = 0.0,
    seed: int = 12002,
    B_ctx: Optional[np.ndarray] = None,
    sector_labels_override: Optional[np.ndarray] = None,
    centroids_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Fit base-sector-conditioned non-Abelian orthogonal Procrustes step operators
    R_{s, m} in O(D) purely from black-box trajectory transitions (Wave 16-C Thms 3 & 5b).

    If `B_ctx` (shape `(N, D_base)`) is provided, Voronoi sectors are partitioned on the base
    manifold `B_ctx` while orthogonal operators `R_{s, m}` act on the fiber `(Z_prev -> Z_next)`.
    Single-stage shrinkage toward global move operator R_global[m]:
      M_{s, m} = sum_{(z_k -> z_{k+1}) in (s, m)} z_k^T z_{k+1}
      R_{s, m} = polar(M_{s, m} + shrink_lambda * R_global[m]) in O(D).
    """
    Xp = row_l2_normalize(np.asarray(Z_prev, dtype=np.float64))
    Xn = row_l2_normalize(np.asarray(Z_next, dtype=np.float64))
    mids = np.asarray(move_ids, dtype=np.int64)
    N, D = Xp.shape
    M_cnt = int(n_moves)
    K = max(1, int(n_sectors))
    X_route = row_l2_normalize(np.asarray(B_ctx, dtype=np.float64)) if B_ctx is not None else Xp

    if centroids_override is not None and sector_labels_override is not None:
        centroids = row_l2_normalize(np.asarray(centroids_override, dtype=np.float64))
        sec_labels = np.asarray(sector_labels_override, dtype=np.int64)
        K = centroids.shape[0]
    else:
        centroids, sec_labels = _deterministic_kmeans_sphere(X_route, n_clusters=K, seed=seed)

    # Global K=1 Procrustes operator per move (canonical nullspace-identity completion)
    R_global = np.broadcast_to(np.eye(D, dtype=np.float64), (M_cnt, D, D)).copy()
    M_global = np.zeros((M_cnt, D, D), dtype=np.float64)
    for m in range(M_cnt):
        mask = mids == m
        if np.any(mask):
            Mm = Xp[mask].T @ Xn[mask]
            M_global[m] = Mm
            R_global[m] = _polar_orth_canonical(Mm)

    # Sector-conditioned single-stage shrunk Procrustes operators
    R_sectors = np.zeros((K, M_cnt, D, D), dtype=np.float64)
    sector_align_sum = 0.0
    global_align_sum = 0.0
    for s in range(K):
        for m in range(M_cnt):
            mask = (sec_labels == s) & (mids == m)
            if np.any(mask):
                M_sm = Xp[mask].T @ Xn[mask]
                M_reg = M_sm + float(shrink_lambda) * R_global[m]
                R_sm = _polar_orth_canonical(M_reg)
                R_sectors[s, m] = R_sm
                # Verify Wave 16-C Thm 3 alignment contribution on training moments
                sector_align_sum += float(np.sum(R_sm * M_sm))
                global_align_sum += float(np.sum(R_global[m] * M_sm))
            else:
                R_sectors[s, m] = R_global[m]

    # Exact orthogonality & pairwise non-Abelian commutator diagnostics
    orth_errs = [max_orthogonality_error(R_sectors[s, m]) for s in range(K) for m in range(M_cnt)]
    comm_vals: List[float] = []
    for s in range(K):
        for a in range(M_cnt):
            for b in range(a + 1, M_cnt):
                comm = R_sectors[s, a] @ R_sectors[s, b] - R_sectors[s, b] @ R_sectors[s, a]
                comm_vals.append(float(np.linalg.norm(comm, ord="fro")))

    return {
        "mode": "procrustes_sector_orth",
        "n_sectors": K,
        "n_moves": M_cnt,
        "dim": D,
        "shrink_lambda": float(shrink_lambda),
        "centroids": centroids,
        "R_global": R_global,
        "R_sectors": R_sectors,
        "max_orth_err": float(max(orth_errs)) if orth_errs else 0.0,
        "mean_commutator_frob": float(np.mean(comm_vals)) if comm_vals else 0.0,
        "max_commutator_frob": float(max(comm_vals)) if comm_vals else 0.0,
        "train_sector_alignment": float(sector_align_sum / max(N, 1)),
        "train_global_alignment": float(global_align_sum / max(N, 1)),
    }


def fit_abelian_step_bank(
    Z_prev: np.ndarray,
    Z_next: np.ndarray,
    move_ids: np.ndarray,
    n_moves: int,
    n_sectors: int = 2,
    seed: int = 12002,
    B_ctx: Optional[np.ndarray] = None,
    centroids_override: Optional[np.ndarray] = None,
    sector_labels_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Matched-DOF data-fitted commuting Abelian torus SO(2)^{D/2} step bank (Wave 16-C Thm 5b).
    All operators within each sector share a single data-fitted real Schur basis Q_ab,
    guaranteeing exact pairwise commutation ||[U_a, U_b]||_F < 1e-13.
    """
    Xp = row_l2_normalize(np.asarray(Z_prev, dtype=np.float64))
    Xn = row_l2_normalize(np.asarray(Z_next, dtype=np.float64))
    mids = np.asarray(move_ids, dtype=np.int64)
    _, D = Xp.shape
    M_cnt = int(n_moves)
    K = max(1, int(n_sectors))
    X_route = row_l2_normalize(np.asarray(B_ctx, dtype=np.float64)) if B_ctx is not None else Xp

    if centroids_override is not None and sector_labels_override is not None:
        centroids = row_l2_normalize(np.asarray(centroids_override, dtype=np.float64))
        sec_labels = np.asarray(sector_labels_override, dtype=np.int64)
        K = centroids.shape[0]
    else:
        centroids, sec_labels = _deterministic_kmeans_sphere(X_route, n_clusters=K, seed=seed)

    R_sectors = np.zeros((K, M_cnt, D, D), dtype=np.float64)
    max_comm = 0.0
    max_orth = 0.0
    for s in range(K):
        # Fit a single data-driven Schur basis Q_ab for sector s from its most frequent move
        sec_mask = sec_labels == s
        best_m = 0
        best_cnt = -1
        for m in range(M_cnt):
            cnt = int(np.sum(sec_mask & (mids == m)))
            if cnt > best_cnt:
                best_cnt, best_m = cnt, m
        seed_mask = sec_mask & (mids == best_m)
        if np.any(seed_mask):
            R_seed = _polar_orth_canonical(Xp[seed_mask].T @ Xn[seed_mask])
            Q_ab = real_schur_torus_basis(R_seed)
        else:
            Q_ab = np.eye(D, dtype=np.float64)

        sec_ops = []
        for m in range(M_cnt):
            mask = sec_mask & (mids == m)
            if np.any(mask):
                R_sm = fit_abelian_torus_u1(Xp[mask].T @ Xn[mask], Q_basis=Q_ab)
            else:
                R_sm = np.eye(D, dtype=np.float64)
            R_sectors[s, m] = R_sm
            sec_ops.append(R_sm)
            max_orth = max(max_orth, max_orthogonality_error(R_sm))
        max_comm = max(max_comm, max_pairwise_commutator(sec_ops))

    return {
        "mode": "abelian_torus_SO2",
        "n_sectors": K,
        "n_moves": M_cnt,
        "dim": D,
        "centroids": centroids,
        "R_sectors": R_sectors,
        "max_orth_err": float(max_orth),
        "max_commutator_frob": float(max_comm),
    }


def fit_ridge_step_bank(
    Z_prev: np.ndarray,
    Z_next: np.ndarray,
    move_ids: np.ndarray,
    n_moves: int,
    n_sectors: int = 2,
    ridge_lambda: float = 1e-2,
    seed: int = 12002,
    B_ctx: Optional[np.ndarray] = None,
    centroids_override: Optional[np.ndarray] = None,
    sector_labels_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Unconstrained non-orthogonal Ridge linear step operator bank."""
    Xp = row_l2_normalize(np.asarray(Z_prev, dtype=np.float64))
    Xn = row_l2_normalize(np.asarray(Z_next, dtype=np.float64))
    mids = np.asarray(move_ids, dtype=np.int64)
    _, D = Xp.shape
    M_cnt = int(n_moves)
    K = max(1, int(n_sectors))
    X_route = row_l2_normalize(np.asarray(B_ctx, dtype=np.float64)) if B_ctx is not None else Xp

    if centroids_override is not None and sector_labels_override is not None:
        centroids = row_l2_normalize(np.asarray(centroids_override, dtype=np.float64))
        sec_labels = np.asarray(sector_labels_override, dtype=np.int64)
        K = centroids.shape[0]
    else:
        centroids, sec_labels = _deterministic_kmeans_sphere(X_route, n_clusters=K, seed=seed)

    R_sectors = np.zeros((K, M_cnt, D, D), dtype=np.float64)
    for s in range(K):
        for m in range(M_cnt):
            mask = (sec_labels == s) & (mids == m)
            if np.any(mask):
                G_uu = Xp[mask].T @ Xp[mask]
                M_uv = Xp[mask].T @ Xn[mask]
                R_sectors[s, m] = fit_ridge_linear_operator(G_uu, M_uv, reg_lam=ridge_lambda)
            else:
                R_sectors[s, m] = np.eye(D, dtype=np.float64)

    return {
        "mode": "ridge_linear",
        "n_sectors": K,
        "n_moves": M_cnt,
        "dim": D,
        "centroids": centroids,
        "R_sectors": R_sectors,
    }


def rollout_associative_step_chain(
    z0: np.ndarray,
    move_seq: Sequence[int],
    bank: Dict[str, Any],
    base_vec: Optional[np.ndarray] = None,
    renorm_each_step: bool = True,
) -> Dict[str, Any]:
    """
    Pure analytical multi-step spherical rollout via matrix multiplication:
      z_k = norm(z_{k-1} @ R_{s_k, m_k}),
    where sector s_k = argmax_s <route_vec, centroid_s> (`route_vec = base_vec` if provided,
    else `z_{k-1}`). Accumulates the exact associative composite operator R_super = R_1 @ ... @ R_L.
    """
    z = np.asarray(z0, dtype=np.float64).copy()
    nrm = float(np.linalg.norm(z))
    if nrm > 1e-12:
        z /= nrm
    b_route = None
    if base_vec is not None:
        b_route = np.asarray(base_vec, dtype=np.float64).copy()
        bn = float(np.linalg.norm(b_route))
        if bn > 1e-12:
            b_route /= bn
    D = len(z)
    centroids = bank["centroids"]
    R_sectors = bank["R_sectors"]

    traj = [z.copy()]
    R_super = np.eye(D, dtype=np.float64)
    chosen_sectors: List[int] = []
    for m in move_seq:
        r_vec = b_route if b_route is not None else z
        s_idx = int(np.argmax(r_vec @ centroids.T)) if centroids.shape[0] > 1 else 0
        chosen_sectors.append(s_idx)
        R_op = R_sectors[s_idx, int(m)]
        z = z @ R_op
        if renorm_each_step:
            zn = float(np.linalg.norm(z))
            if zn > 1e-12:
                z = z / zn
        R_super = R_super @ R_op
        traj.append(z.copy())

    z_via_super = np.asarray(z0, dtype=np.float64)
    z_via_super = z_via_super / max(float(np.linalg.norm(z_via_super)), 1e-12)
    z_via_super = z_via_super @ R_super
    z_via_super = z_via_super / max(float(np.linalg.norm(z_via_super)), 1e-12)

    return {
        "z_final": z,
        "traj": np.stack(traj, axis=0),
        "R_super": R_super,
        "chosen_sectors": chosen_sectors,
        "associativity_err": float(np.linalg.norm(z - z_via_super)),
    }


def competing_basin_contrastive_relax(
    z_init: np.ndarray,
    z_pos: np.ndarray,
    z_err: np.ndarray,
    w_err: float,
    alpha_ctrl: float,
    step_size: float = 0.16,
    n_steps: int = 45,
) -> Dict[str, Any]:
    """
    Exact multi-attractor competing-basin spherical relaxation (Wave 16-C Theorem 4):
      E_comp(z; w_err, alpha_ctrl) = -1/2 <z, z_pos>^2 - 1/2 (w_err - alpha_ctrl) <z, z_err>^2
                                   = E_contrastive(z; alpha_eff = alpha_ctrl - w_err).

    When w_err > c^2 (c = <z_pos, z_err>), positive-only (alpha_ctrl = 0) is trapped at z_err,
    whereas shifted-Goldilocks alpha_ctrl in (w_err + c^2, w_err + 1/c^2) destroys the rival trap.
    """
    zp = np.asarray(z_pos, dtype=np.float64)
    zp = zp / max(float(np.linalg.norm(zp)), 1e-12)
    ze = np.asarray(z_err, dtype=np.float64)
    ze = ze / max(float(np.linalg.norm(ze)), 1e-12)
    c = float(np.clip(abs(np.dot(zp, ze)), 1e-6, 1.0 - 1e-6))
    alpha_eff = float(alpha_ctrl - w_err)
    rel = contrastive_spherical_relaxation(
        z_init,
        zp,
        ze,
        alpha=alpha_eff,
        step_size=step_size,
        n_steps=n_steps,
    )
    zf = rel["z_final"]
    return {
        "z_final": zf,
        "alpha_eff": alpha_eff,
        "overlap_c": c,
        "shifted_goldilocks_lo": float(w_err + c * c),
        "shifted_goldilocks_hi": float(w_err + 1.0 / (c * c)),
        "cos_pos": float(np.dot(zf, zp)),
        "cos_err": float(np.dot(zf, ze)),
        "energy_final": float(contrastive_basin_energy(zf, zp, ze, alpha_eff)),
        "energy_init": float(contrastive_basin_energy(z_init, zp, ze, alpha_eff)),
    }


def eval_context_anchored_negation_reflection(
    Z_a: np.ndarray,
    Z_b: np.ndarray,
    M_ctx_hat: np.ndarray,
    P_learned: np.ndarray,
    m_static: np.ndarray,
    n_rand_draws: int = 100,
    seed: int = 12009,
) -> Dict[str, Any]:
    """
    Evaluate Wave 16-C Theorem 2 exact anchor-radius & random-projector floor decomposition:
      ||T_{m_hat, P}(a) - b||^2 - ||a - b||^2 = 4 ||P(m - m_hat)||^2 - 4 ||P d||^2,
    comparing static centroid m_static, context-anchored midpoint M_ctx_hat, true own midpoint m,
    and a 100-draw rank-matched random orthogonal projector floor at M_ctx_hat and at m.
    """
    A = np.asarray(Z_a, dtype=np.float64)
    B = np.asarray(Z_b, dtype=np.float64)
    M_hat = np.asarray(M_ctx_hat, dtype=np.float64)
    P = np.asarray(P_learned, dtype=np.float64)
    m_bar = np.asarray(m_static, dtype=np.float64)
    N, D = A.shape
    rank_eff = max(1, int(round(float(np.trace(P)))))

    def _pair_sq_gain_and_dcos(anchor_mat: np.ndarray, P_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Strictly causal one-way forward a -> b evaluation (zero backward target-a peeking)."""
        sq_gains = np.empty(N, dtype=np.float64)
        dcos = np.empty(N, dtype=np.float64)
        for i in range(N):
            a_i, b_i, mh = A[i], B[i], anchor_mat[i]
            ta = apply_affine_reflection(a_i, mh, P_mat)
            base_sq = float(np.sum((a_i - b_i) ** 2))
            sq_gains[i] = base_sq - float(np.sum((ta - b_i) ** 2))
            a_u = a_i / max(float(np.linalg.norm(a_i)), 1e-12)
            b_u = b_i / max(float(np.linalg.norm(b_i)), 1e-12)
            ta_u = ta / max(float(np.linalg.norm(ta)), 1e-12)
            dcos[i] = float(np.dot(ta_u, b_u)) - float(np.dot(a_u, b_u))
        return sq_gains, dcos

    M_true = 0.5 * (A + B)
    M_stat = np.broadcast_to(m_bar[None, :], (N, D))
    sq_stat, dcos_stat = _pair_sq_gain_and_dcos(M_stat, P)
    sq_ctx, dcos_ctx = _pair_sq_gain_and_dcos(M_hat, P)
    sq_own, dcos_own = _pair_sq_gain_and_dcos(M_true, P)

    # Exact Wave 16-C Theorem 2 identity check on M_hat
    D_half = 0.5 * (A - B)
    thm2_pred_sq_gain = 4.0 * np.sum((D_half @ P) ** 2, axis=1) - 4.0 * np.sum(((M_true - M_hat) @ P) ** 2, axis=1)
    thm2_max_err = float(np.max(np.abs(sq_ctx - thm2_pred_sq_gain)))
    frac_inside_radius = float(np.mean(np.sum(((M_true - M_hat) @ P) ** 2, axis=1) < np.sum((D_half @ P) ** 2, axis=1)))
    inv_err = max(
        float(np.linalg.norm(apply_affine_reflection(apply_affine_reflection(A[i], M_hat[i], P), M_hat[i], P) - A[i]))
        for i in range(N)
    )

    # 100-draw random rank-matched projector floor at BOTH M_hat and M_true
    rng = np.random.default_rng(seed)
    rand_dcos_ctx = np.zeros(N, dtype=np.float64)
    rand_dcos_own = np.zeros(N, dtype=np.float64)
    rand_sq_own = np.zeros(N, dtype=np.float64)
    for _ in range(int(n_rand_draws)):
        Q_r, _ = np.linalg.qr(rng.standard_normal((D, rank_eff)))
        P_r = Q_r @ Q_r.T
        _, dc_c = _pair_sq_gain_and_dcos(M_hat, P_r)
        sq_o, dc_o = _pair_sq_gain_and_dcos(M_true, P_r)
        rand_dcos_ctx += dc_c / float(n_rand_draws)
        rand_dcos_own += dc_o / float(n_rand_draws)
        rand_sq_own += sq_o / float(n_rand_draws)

    analytic_sq_floor = float(np.mean((4.0 * rank_eff / float(D)) * np.sum(D_half ** 2, axis=1)))
    return {
        "n_pairs": int(N),
        "rank_eff": int(rank_eff),
        "thm2_identity_max_err": thm2_max_err,
        "involution_max_err": float(inv_err),
        "frac_ctx_inside_anchor_radius": frac_inside_radius,
        "static_mean_dcos": float(np.mean(dcos_stat)),
        "ctx_anchored_dcos": float(np.mean(dcos_ctx)),
        "own_midpoint_dcos": float(np.mean(dcos_own)),
        "rand_P_ctx_dcos_floor": float(np.mean(rand_dcos_ctx)),
        "rand_P_own_dcos_floor": float(np.mean(rand_dcos_own)),
        "analytic_own_sq_floor_4r_over_D": analytic_sq_floor,
        "empirical_rand_own_sq_floor": float(np.mean(rand_sq_own)),
        "per_pair_dcos_static": dcos_stat,
        "per_pair_dcos_ctx": dcos_ctx,
        "per_pair_dcos_own": dcos_own,
        "per_pair_dcos_rand_ctx": rand_dcos_ctx,
        "per_pair_dcos_rand_own": rand_dcos_own,
    }


def select_d_optimal_prompt_subset(
    X_prompts: np.ndarray,
    budget_k: int,
    eps_reg: float = 0.1,
) -> Dict[str, Any]:
    """
    Greedy D-optimal Sherman-Morrison active teacher query selection (Wave 16-C Theorem 5c),
    wrapping `zero_nn.living_manifold.select_max_surprise_subset`.
    """
    X = row_l2_normalize(np.asarray(X_prompts, dtype=np.float64))
    res = select_max_surprise_subset(X, k=int(budget_k), eps0=float(eps_reg))
    idx = np.asarray(res.indices, dtype=np.int64)
    # Exact logdet(I + (1/eps) X_S^T X_S)
    Xs = X[idx]
    _, logdet_val = np.linalg.slogdet(np.eye(X.shape[1], dtype=np.float64) + (Xs.T @ Xs) / float(eps_reg))
    return {
        "selected_indices": idx,
        "logdet_volume": float(logdet_val),
        "step_surprises": np.asarray(res.gains, dtype=np.float64),
    }

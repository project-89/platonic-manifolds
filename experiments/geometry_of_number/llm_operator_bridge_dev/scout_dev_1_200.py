"""DEV-only (1..200) exploratory scout for Experiment R-J3: Non-Commuting Arithmetic Operator
Alignment & Living CliffordCLR Inside Frozen Open-Weights LLMs.

STRICTLY DEV ONLY (integers 1..200 from rj2_dev_1_200, OLMo-2-7B & Qwen2.5-7B).
NEVER touches sealed confirmatory 201..999 or unseen holdout models!
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.llm_prime_microscope.geometry import (
    build_decimal_basis,
    build_extended_basis,
    residualize_train_only,
    top_k_pca_gram,
    unit_rows,
)
from experiments.geometry_of_number.llm_prime_microscope.physics import (
    cayley_so,
    project_so_nearest,
    eval_living_F_and_rate,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import (
    bessel_r0,
    clr_cost_exact,
    clr_cost_slope,
)


def build_dec2_basis(ns: np.ndarray, tok_lens: np.ndarray | None = None) -> np.ndarray:
    """Nonlinear digit-pair interaction basis DEC2 = span(Q_dec, all (d1,d0) pairs + (d2,d1) pairs)."""
    Q_dec = build_decimal_basis(ns, tok_lens)
    n_arr = np.asarray(ns, dtype=np.int64)
    d2 = (n_arr // 100) % 10
    d1 = (n_arr // 10) % 10
    d0 = n_arr % 10
    cols = []
    # Last two digits (d1, d0) -> completely spans mod 4, mod 20, mod 25, mod 50, mod 100!
    pair10 = d1 * 10 + d0
    for v in sorted(set(int(x) for x in pair10)):
        cols.append((pair10 == v).astype(np.float64))
    # Also (d2, d1) pairs
    pair21 = d2 * 10 + d1
    for v in sorted(set(int(x) for x in pair21)):
        cols.append((pair21 == v).astype(np.float64))
    extra = np.column_stack(cols)
    extra_perp = extra - Q_dec @ (Q_dec.T @ extra)
    norms = np.linalg.norm(extra_perp, axis=0)
    keep = norms > 1e-10
    if not np.any(keep):
        return Q_dec
    E = extra_perp[:, keep] / norms[None, keep]
    U, s, _ = np.linalg.svd(E, full_matrices=False)
    r = int(np.sum(s > 1e-10 * s[0]))
    Q_tail = U[:, :r]
    Q_tail = Q_tail - Q_dec @ (Q_dec.T @ Q_tail)
    Q_tail, _ = np.linalg.qr(Q_tail, mode="reduced")
    return np.hstack([Q_dec, Q_tail])


def fit_ridge_op(X_src: np.ndarray, X_dst: np.ndarray, lam: float = 1e-1) -> Tuple_op if False else tuple:
    """Fit affine linear transition operator y ~ x @ A + b via ridge regression (strictly on train!)."""
    N, D = X_src.shape
    X_aug = np.hstack([X_src, np.ones((N, 1), dtype=np.float64)])
    reg = np.eye(D + 1, dtype=np.float64) * lam
    reg[D, D] = 1e-8  # tiny intercept reg
    W = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ X_dst)
    return W[:D, :], W[D, :]


def fit_linear_op(X_src: np.ndarray, X_dst: np.ndarray, lam: float = 1e-1) -> np.ndarray:
    """Fit homogeneous linear transition operator y ~ x @ A via ridge regression."""
    D = X_src.shape[1]
    return np.linalg.solve(X_src.T @ X_src + lam * np.eye(D), X_src.T @ X_dst)


def apply_op(X: np.ndarray, A: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    Y = X @ A
    if b is not None:
        Y = Y + b[None, :]
    return Y


def cosine_rows(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    Un = unit_rows(U)
    Vn = unit_rows(V)
    return np.sum(Un * Vn, axis=1)


def commutator_sv_spectrum(ops: list[np.ndarray]) -> np.ndarray:
    """Singular values of linear map L(X) = [X A_1 - A_1 X, ..., X A_m - A_m X] on D x D matrices.

    If L(X) = 0 has a 1-dimensional kernel spanned only by I_D (so commutant = scalar matrices,
    and intersected with O(D) collapses to {+I, -I}), then s[-1] = 0 and s[-2] > 0!
    """
    D = ops[0].shape[0]
    I = np.eye(D, dtype=np.float64)
    blocks = []
    for A in ops:
        # vec(X A - A X) = (A^T kron I - I kron A) vec(X)  [using Fortran/column-major or row-major consistently]
        # Let's use explicit row-major vec(M) = M.reshape(-1):
        # (X A)_{ij} = sum_k X_{ik} A_{kj} -> kron(I, A^T) vec(X)
        # (A X)_{ij} = sum_k A_{ik} X_{kj} -> kron(A, I) vec(X)
        blocks.append(np.kron(I, A.T) - np.kron(A, I))
    M = np.vstack(blocks)
    # Also test restricted to skew-symmetric matrices X in so(D) (tangent space of O(D) at I!)
    s_all = np.linalg.svd(M, compute_uv=False)
    # Restrict to skew-symmetric basis (dim = D*(D-1)/2): tangent space of O(D) commutant!
    skew_basis = []
    for i in range(D):
        for j in range(i + 1, D):
            E = np.zeros((D, D), dtype=np.float64)
            E[i, j] = 1.0 / np.sqrt(2.0)
            E[j, i] = -1.0 / np.sqrt(2.0)
            skew_basis.append(E.reshape(-1))
    B_skew = np.column_stack(skew_basis)  # (D^2, D*(D-1)/2)
    s_so = np.linalg.svd(M @ B_skew, compute_uv=False)
    return s_all, s_so


def run_joint_living_clr(
    ZA_tr: np.ndarray,
    ZB_tr: np.ndarray,
    ZA_te: np.ndarray,
    ZB_te: np.ndarray,
    is_true: np.ndarray,
    ZA_op_list: list[np.ndarray],
    ZB_op_list: list[np.ndarray],
    w_op: float,
    r_clr: float,
    mode: str = "live",
    T_end: float = 32.0,
    dt: float = 0.02,
    eta_R: float = 2.5,
    eta_K: float = 0.8,
    K_init_val: float = 0.6,
    seed: int = 0,
):
    """Zero-clamp living CliffordCLR with joint point + operator-transport consistency!

    Per-site alignment c_i(R) = (1 - w_op) <u_{A,i} R, u_{B,i}> + (w_op / L) sum_l <v_{A,l,i} R, v_{B,l,i}>
    where v_{A,l,i} = unit(u_{A,i} A_l^{(A)}) and v_{B,l,i} = unit(u_{B,i} A_l^{(B)}) are the
    model-internal predicted operator-shifted targets! Notice:
      - |c_i(R)| <= 1 identically (convex combination of unit inner products!)
      - Exact gradient wrt R is simply G_euc = (1/M) sum_i K_i [ (1-w_op) u_A u_B^T + (w_op/L) sum_l v_A v_B^T ]!
      - ZERO clamps, ZERO external work, exact Foundation CLR Lyapunov ascent!
      - If i is a true pair, BOTH point AND operator-shifted points align under R!
      - If i is a mirror-rival lie, even if point i accidentally aligns with partner M-1-i,
        stepping +1 or x2 moves i forward while mirror partner moves BACKWARD/diverges,
        destroying rival alignment c_i(R) below 4/r!!
    """
    M, D = ZA_tr.shape
    L = len(ZA_op_list)

    def eval_F_rate(R, K, living_K, za0, za_ops):
        c = (1.0 - w_op) * np.sum((za0 @ R) * ZB_tr, axis=1)
        G_euc = (1.0 - w_op) * (za0.T @ (K[:, None] * ZB_tr)) / float(M)
        if L > 0 and w_op > 0.0:
            wl = w_op / float(L)
            for vA, vB in zip(za_ops, ZB_op_list):
                c = c + wl * np.sum((vA @ R) * vB, axis=1)
                G_euc = G_euc + wl * (vA.T @ (K[:, None] * vB)) / float(M)
        phi = clr_cost_exact(K, r_clr)
        F_val = float(np.mean(K * c - phi))
        A = R.T @ G_euc
        xi = 0.5 * (A - A.T)
        rot_rate = eta_R * float(np.sum(xi * xi))
        if living_K:
            r0 = bessel_r0(K)
            slope = clr_cost_slope(K, r_clr)
            dK = eta_K * (c * r0 - 2.0 * K / r_clr)
            k_rate = float(np.mean((c - slope) * dK))
        else:
            dK = np.zeros_like(K)
            k_rate = 0.0
        return F_val, rot_rate + k_rate, xi, dK, c

    rng = np.random.default_rng(seed)
    best_F = -1e18
    best = None
    n_steps = int(round(T_end / dt))
    living_K = (mode == "live")

    for flip in (1.0, -1.0):
        za0 = ZA_tr.copy(); za0[:, 0] *= flip
        zate = ZA_te.copy(); zate[:, 0] *= flip
        za_ops = []
        for vA in ZA_op_list:
            vf = vA.copy(); vf[:, 0] *= flip
            za_ops.append(vf)
        # Joint Procrustes warm start (using stacked weighted pairs)
        if L > 0 and w_op > 0.0:
            A_stk = [np.sqrt(1.0 - w_op) * za0] + [np.sqrt(w_op / L) * vA for vA in za_ops]
            B_stk = [np.sqrt(1.0 - w_op) * ZB_tr] + [np.sqrt(w_op / L) * vB for vB in ZB_op_list]
            R_p, _ = orthogonal_procrustes(np.vstack(A_stk), np.vstack(B_stk))
        else:
            R_p, _ = orthogonal_procrustes(za0, ZB_tr)

        for rep in range(2):
            if rep == 0:
                R = project_so_nearest(R_p)
            else:
                S = rng.normal(0.0, 0.5, size=(D, D))
                R = cayley_so(0.5 * (S - S.T))
            K = np.full(M, K_init_val, dtype=np.float64)
            for _ in range(n_steps):
                _, _, xi1, dK1, _ = eval_F_rate(R, K, living_K, za0, za_ops)
                R_m = R @ cayley_so(0.5 * dt * eta_R * xi1)
                K_m = K + 0.5 * dt * dK1
                _, _, xi2, dK2, _ = eval_F_rate(R_m, K_m, living_K, za0, za_ops)
                R = R @ cayley_so(dt * eta_R * xi2)
                K = K + dt * dK2
            F_end, _, _, _, c_fin = eval_F_rate(R, K, living_K, za0, za_ops)
            if F_end > best_F:
                best_F = F_end
                cos_te = float(np.mean(np.sum((zate @ R) * ZB_te, axis=1)))
                sim = (zate @ R) @ ZB_te.T
                top1 = float(np.mean(np.argmax(sim, axis=1) == np.arange(len(ZB_te))))
                u = float(mannwhitneyu(K[is_true], K[~is_true], alternative="greater").statistic)
                auc_k = u / float(is_true.sum() * (~is_true).sum())
                uc = float(mannwhitneyu(c_fin[is_true], c_fin[~is_true], alternative="greater").statistic)
                auc_c = uc / float(is_true.sum() * (~is_true).sum())
                thr = 4.0 / r_clr
                best = {
                    "held_cos": cos_te,
                    "held_top1": top1,
                    "lie_auc": auc_k,
                    "align_auc": auc_c,
                    "K_ratio": float(np.mean(K[is_true]) / max(np.mean(K[~is_true]), 1e-12)),
                    "true_gt_thr": float(np.mean(c_fin[is_true] > thr)),
                    "rival_gt_thr": float(np.mean(c_fin[~is_true] > thr)),
                    "gap": float(np.mean(c_fin[is_true]) - np.mean(c_fin[~is_true])),
                }
    return best


def main():
    dev_dir = Path(os.environ.get("RJ2_DEV_CACHE", ""))
    if not dev_dir.exists():
        raise FileNotFoundError("Set RJ2_DEV_CACHE to rj2_dev_1_200 directory.")

    olmo = np.load(dev_dir / "olmo2_7b_base_dev_1_200.npz")
    qwen = np.load(dev_dir / "qwen25_7b_base_dev_1_200.npz")
    ns = olmo["integers"].astype(np.int64)  # 1..200

    # Half-depth: OLMo L16 (32 layers), Qwen L14 (28 layers)
    models = {
        "olmo2": (olmo["H_p_integer"][16].astype(np.float64), olmo["H_p_number"][16].astype(np.float64), olmo["tok_len_p_integer"]),
        "qwen25": (qwen["H_p_integer"][14].astype(np.float64), qwen["H_p_number"][14].astype(np.float64), qwen["tok_len_p_integer"]),
    }

    print("=== DEV 1..200 SCOUT: PART 1 — TRANSITION OPERATORS & WEYL CLASH (A_x2 A_+1 vs A_+1^2 A_x2) ===")
    # Use 1..200 with deterministic split of Weyl pentuples n in [10, 98] (so n, n+1, 2n, 2n+1, 2n+2 all in 10..198!)
    # Even better: test BOTH full 1..200 AND 100..200 (uniform 3-digit!)
    # On 1..200: 1..99 has 99 Weyl pentuples {n, n+1, 2n, 2n+1, 2n+2} inside 1..200!
    weyl_ns = np.arange(10, 99, dtype=np.int64)  # 89 2-digit -> 2/3-digit pentuples (avoid 1-digit quirks)
    rng = np.random.default_rng(42)
    perm_w = rng.permutation(len(weyl_ns))
    tr_w = np.sort(weyl_ns[perm_w[:55]])
    te_w = np.sort(weyl_ns[perm_w[55:]])  # 34 strictly held-out Weyl pentuples!
    # Also hold out ALL integers participating in te_w targets? Better: split all 200 integers into 120 tr / 80 te!
    # For operator fitting: fit A_+1 on (n, n+1) where n NOT in te_w and 2n not in ...
    # Simplest clean zero-leakage DEV test: fit PCA + Q_dec on non-te_w_all, fit A_+1 and A_x2 strictly on training pairs
    # disjoint from te_w sources!
    te_set = set(int(x) for x in te_w)

    for space in ("raw", "dec", "dec2"):
        print(f"\n--- SPACE: {space.upper()} (k=16) ---")
        Z_by_model = {}
        Ops_by_model = {}
        for mname, (X_int, X_num, tl) in models.items():
            if space == "raw":
                Q = None
            elif space == "dec":
                Q = build_decimal_basis(ns, tl)
            else:
                Q = build_dec2_basis(ns, tl)

            # Fit projection & PCA on all indices NOT in te_w (strictly held-out te_w sources!)
            tr_idx = np.array([i for i, n in enumerate(ns) if int(n) not in te_set], dtype=np.int64)
            te_idx = np.array([i for i, n in enumerate(ns) if int(n) in te_set], dtype=np.int64)
            if Q is not None:
                X_tr, X_te = residualize_train_only(X_int, Q, tr_idx, te_idx)
            else:
                X_tr, X_te = X_int[tr_idx], X_int[te_idx]
            mu = X_tr.mean(axis=0, keepdims=True)
            Z_tr, Z_te = top_k_pca_gram(X_tr - mu, X_te - mu, k=16)
            Z = np.zeros((len(ns), Z_tr.shape[1]), dtype=np.float64)
            Z[tr_idx] = unit_rows(Z_tr)
            Z[te_idx] = unit_rows(Z_te)
            Z_by_model[mname] = Z

            # Fit A_+1 on (n, n+1) where n in [1..199] and n not in te_set and n+1 not in te_set
            p1_src = [n - 1 for n in range(1, 200) if n not in te_set and (n + 1) not in te_set]
            p1_dst = [n for n in range(1, 200) if n not in te_set and (n + 1) not in te_set]
            A_p1, b_p1 = fit_ridge_op(Z[p1_src], Z[p1_dst], lam=0.5)
            A_p1_lin = fit_linear_op(Z[p1_src], Z[p1_dst], lam=0.5)

            # Fit A_x2 on (n, 2n) where n in [1..100] and n not in te_set
            x2_src = [n - 1 for n in range(1, 101) if n not in te_set]
            x2_dst = [2 * n - 1 for n in range(1, 101) if n not in te_set]
            A_x2, b_x2 = fit_ridge_op(Z[x2_src], Z[x2_dst], lam=0.5)
            A_x2_lin = fit_linear_op(Z[x2_src], Z[x2_dst], lam=0.5)

            # Fit A_+10 control
            p10_src = [n - 1 for n in range(1, 191) if n not in te_set]
            p10_dst = [n + 9 for n in range(1, 191) if n not in te_set]
            A_p10, b_p10 = fit_ridge_op(Z[p10_src], Z[p10_dst], lam=0.5)

            Ops_by_model[mname] = (A_p1_lin, A_x2_lin, A_p1, b_p1, A_x2, b_x2)

            # Evaluate held-out te_w (n -> n+1, n -> 2n, and Weyl paths!)
            idx_n = te_w - 1
            idx_n1 = te_w
            idx_2n = 2 * te_w - 1
            idx_2n1 = 2 * te_w
            idx_2n2 = 2 * te_w + 1

            pred_p1 = apply_op(Z[idx_n], A_p1, b_p1)
            pred_x2 = apply_op(Z[idx_n], A_x2, b_x2)
            pred_p10 = apply_op(Z[idx_n], A_p10, b_p10)
            cos_p1 = float(np.mean(cosine_rows(pred_p1, Z[idx_n1])))
            cos_id_p1 = float(np.mean(cosine_rows(Z[idx_n], Z[idx_n1])))
            cos_x2 = float(np.mean(cosine_rows(pred_x2, Z[idx_2n])))
            cos_id_x2 = float(np.mean(cosine_rows(Z[idx_n], Z[idx_2n])))
            cos_p10 = float(np.mean(cosine_rows(pred_p10, Z[te_w + 9])))

            # WEYL CLASH ON HELD-OUT PENTUPLES:
            # Path A: T_x2(T_+1(x_n))   -> should hit 2(n+1) = 2n + 2!
            # Path B: T_+1(T_+1(T_x2(x_n))) -> should ALSO hit 2n + 2!
            # Naive Commuting Path C: T_+1(T_x2(x_n)) -> hits 2n + 1!
            path_x2_p1 = apply_op(apply_op(Z[idx_n], A_p1, b_p1), A_x2, b_x2)
            path_p1p1_x2 = apply_op(apply_op(apply_op(Z[idx_n], A_x2, b_x2), A_p1, b_p1), A_p1, b_p1)
            path_p1_x2 = apply_op(apply_op(Z[idx_n], A_x2, b_x2), A_p1, b_p1)

            weyl_agree = float(np.mean(cosine_rows(path_x2_p1, path_p1p1_x2)))
            naive_agree = float(np.mean(cosine_rows(path_x2_p1, path_p1_x2)))
            # And against TRUE held-out targets Z[2n+2] vs Z[2n+1]!
            hit_2n2_from_weyl = float(np.mean(cosine_rows(path_x2_p1, Z[idx_2n2])))
            hit_2n1_from_weyl = float(np.mean(cosine_rows(path_x2_p1, Z[idx_2n1])))
            hit_2n2_from_p1p1x2 = float(np.mean(cosine_rows(path_p1p1_x2, Z[idx_2n2])))
            hit_2n1_from_p1x2 = float(np.mean(cosine_rows(path_p1_x2, Z[idx_2n1])))

            # Carry vs non-carry on +1 (held out n % 10 == 9 vs != 9)
            carry_m = (te_w % 10) == 9
            c_nc = float(np.mean(cosine_rows(pred_p1[~carry_m], Z[idx_n1[~carry_m]])))
            c_cy = float(np.mean(cosine_rows(pred_p1[carry_m], Z[idx_n1[carry_m]]))) if carry_m.any() else float("nan")

            # Commutant SV spectrum on SO(k) tangent space
            _, s_so_1 = commutator_sv_spectrum([A_p1_lin])
            _, s_so_2 = commutator_sv_spectrum([A_p1_lin, A_x2_lin])

            print(
                f"  {mname:6s} | +1: {cos_p1:.3f} (id={cos_id_p1:.3f}, nc={c_nc:.3f}, cy={c_cy:.3f}) | "
                f"x2: {cos_x2:.3f} (id={cos_id_x2:.3f}) | +10: {cos_p10:.3f}"
            )
            print(
                f"         | WEYL: cos(x2*p1, p1^2*x2)={weyl_agree:.3f} vs naive cos(x2*p1, p1*x2)={naive_agree:.3f} "
                f"(Δ={weyl_agree - naive_agree:+.3f})"
            )
            print(
                f"         | TARGETS: x2*p1->2n+2={hit_2n2_from_weyl:.3f} vs 2n+1={hit_2n1_from_weyl:.3f} "
                f"(Δ={hit_2n2_from_weyl - hit_2n1_from_weyl:+.3f}) | "
                f"p1^2*x2->2n+2={hit_2n2_from_p1p1x2:.3f} | p1*x2->2n+1={hit_2n1_from_p1x2:.3f}"
            )
            print(
                f"         | so(16) commutant min_sv: 1-op(+1)={s_so_1[-1]:.4f} -> 2-op(+1,x2)={s_so_2[-1]:.4f} "
                f"(ratio={s_so_2[-1]/max(s_so_1[-1],1e-12):.2f}x)"
            )

        # Cross-model operator alignment Q^T A^(A) Q vs A^(B)
        ZA, ZB = Z_by_model["olmo2"], Z_by_model["qwen25"]
        tr_idx = np.array([i for i, n in enumerate(ns) if int(n) not in te_set], dtype=np.int64)
        Q_rot, _ = orthogonal_procrustes(ZA[tr_idx], ZB[tr_idx])
        Ap1_A, Ax2_A = Ops_by_model["olmo2"][0], Ops_by_model["olmo2"][1]
        Ap1_B, Ax2_B = Ops_by_model["qwen25"][0], Ops_by_model["qwen25"][1]

        def mat_cos(M1, M2):
            return float(np.sum(M1 * M2) / max(np.linalg.norm(M1) * np.linalg.norm(M2), 1e-12))

        c_op1 = mat_cos(Q_rot.T @ Ap1_A @ Q_rot, Ap1_B)
        c_op2 = mat_cos(Q_rot.T @ Ax2_A @ Q_rot, Ax2_B)
        # Shuffled Q null
        Q_shuf, _ = orthogonal_procrustes(ZA[rng.permutation(tr_idx)], ZB[tr_idx])
        c_op1_s = mat_cos(Q_shuf.T @ Ap1_A @ Q_shuf, Ap1_B)
        c_op2_s = mat_cos(Q_shuf.T @ Ax2_A @ Q_shuf, Ax2_B)
        print(
            f"  CROSS-MODEL OP ALIGN (OLMo<->Qwen): "
            f"A_+1 cos={c_op1:.3f} (shuf={c_op1_s:.3f}) | A_x2 cos={c_op2:.3f} (shuf={c_op2_s:.3f})"
        )

    print("\n=== DEV 1..200 SCOUT: PART 2 — LIVING CLIFFORD-CLR WITH JOINT OPERATOR CONSISTENCY ON DEC-ORTH (100..200) ===")
    # Test on 100..200 (101 3-digit numbers, exact R-J2 DEV setup) at D=12 with 40% mirror corruption!
    idx3 = np.arange(99, 200, dtype=np.int64)  # integers 100..200
    ns3 = ns[idx3]
    XA3 = models["olmo2"][0][idx3]
    XB3 = models["qwen25"][0][idx3]
    QA3 = build_decimal_basis(ns3, models["olmo2"][2][idx3])
    QB3 = build_decimal_basis(ns3, models["qwen25"][2][idx3])

    rng2 = np.random.default_rng(7)
    perm3 = rng2.permutation(len(ns3))
    tr3 = np.sort(perm3[:60])
    te3 = np.sort(perm3[60:])

    # Fit train-only spheres (D=12) on DEC-ORTH
    XA_tr_r, XA_te_r = residualize_train_only(XA3, QA3, tr3, te3)
    XB_tr_r, XB_te_r = residualize_train_only(XB3, QB3, tr3, te3)
    muA, muB = XA_tr_r.mean(0, keepdims=True), XB_tr_r.mean(0, keepdims=True)
    ZA_tr, ZA_te = top_k_pca_gram(XA_tr_r - muA, XA_te_r - muA, 12)
    ZB_tr, ZB_te = top_k_pca_gram(XB_tr_r - muB, XB_te_r - muB, 12)
    ZA_tr, ZA_te, ZB_tr, ZB_te = unit_rows(ZA_tr), unit_rows(ZA_te), unit_rows(ZB_tr), unit_rows(ZB_te)

    # Fit model-internal operators (+1, +2, -1) STRICTLY inside each model on tr3 consecutive pairs (zero cross-model labels!)
    # Notice: consecutive integer pairs inside tr3 know ONLY each model's own integer index — ZERO cross-model correspondence!
    tr3_ns = ns3[tr3]
    ns_to_pos = {int(v): p for p, v in enumerate(tr3_ns)}
    ops_A, ops_B = [], []
    for delta in (1, 2, 4):
        s_pos = [p for p, v in enumerate(tr3_ns) if (int(v) + delta) in ns_to_pos]
        d_pos = [ns_to_pos[int(tr3_ns[p]) + delta] for p in s_pos]
        Aa = fit_linear_op(ZA_tr[s_pos], ZA_tr[d_pos], lam=0.3)
        Ab = fit_linear_op(ZB_tr[s_pos], ZB_tr[d_pos], lam=0.3)
        ops_A.append(Aa)
        ops_B.append(Ab)

    # 40% structured mirror corruption on ZB_tr
    M = len(tr3)
    n_lie = int(round(0.40 * M))
    lie_idx = np.sort(rng2.choice(M, size=n_lie, replace=False))
    ZB_cor = ZB_tr.copy()
    for li in lie_idx:
        ZB_cor[li] = ZB_tr[M - 1 - int(li)]
    is_true = np.ones(M, dtype=bool)
    is_true[lie_idx] = False

    # Static Procrustes baseline
    Qp, _ = orthogonal_procrustes(ZA_tr, ZB_cor)
    proc_cos = float(np.mean(np.sum((ZA_te @ Qp) * ZB_te, axis=1)))
    print(f"  Static Procrustes (corrupted DEC-ORTH): held_cos={proc_cos:.4f}")

    # Apply each model's OWN internal operator to its OWN points (for ZB_cor, apply Ab to ZB_cor!)
    # Wait: if site i in ZB_cor is a mirror lie (actually integer m = M-1-i), applying Model B's internal +1
    # operator maps it to m+1, whereas Model A's +1 operator maps i to i+1 -> DIFFERENT direction if operators are non-trivial!
    ZA_op_vecs = [unit_rows(ZA_tr @ Aa) for Aa in ops_A]
    ZB_op_vecs = [unit_rows(ZB_cor @ Ab) for Ab in ops_B]

    for w_op in (0.0, 0.35, 0.50):
        for r_clr in (12.0, 10.0):
            res = run_joint_living_clr(
                ZA_tr, ZB_cor, ZA_te, ZB_te, is_true,
                ZA_op_vecs, ZB_op_vecs, w_op=w_op, r_clr=r_clr, seed=11
            )
            print(
                f"  w_op={w_op:.2f}, r={r_clr:4.1f} | cos={res['held_cos']:.4f} (Δ={res['held_cos']-proc_cos:+.4f}) | "
                f"top1={res['held_top1']:.3f} | lie_auc={res['lie_auc']:.3f} | K_rat={res['K_ratio']:.2f}x | "
                f"true>thr={res['true_gt_thr']:.2f}, rival>thr={res['rival_gt_thr']:.2f}, gap={res['gap']:.3f}"
            )


if __name__ == "__main__":
    main()

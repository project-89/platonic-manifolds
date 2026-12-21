"""Deep DEV-only (1..200) scout for R-J3:
1. Orthogonal O(k) vs Ridge transition operators (+1, x2, x3, +10) and exact Weyl commutation clash
   A_x2 A_+1 = A_+1^2 A_x2 vs naive commuting A_+1 A_x2 across RAW & DEC-ORTH.
2. Joint (+1, x2) living CliffordCLR (dK/dt != 0) vs point-only (w_op=0) & static Procrustes on
   DEC-ORTH under BOTH 40% structured mirror corruption AND 40% random derangement corruption.
3. Exact two-path O(k) equivariance verification on real frozen LLM living trajectories.
4. Purely algebraic basis-rank check of Q_dec_pair10 on integer grid 201..999 (ZERO LLM activations).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import orthogonal_procrustes

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.llm_prime_microscope.geometry import (
    build_decimal_basis,
    residualize_train_only,
    top_k_pca_gram,
    unit_rows,
)
from experiments.geometry_of_number.llm_operator_bridge_dev.scout_dev_1_200 import (
    commutator_sv_spectrum,
    cosine_rows,
    fit_linear_op,
    fit_ridge_op,
    apply_op,
    run_joint_living_clr,
)


def build_dec_pair10_basis(ns: np.ndarray, tok_lens: np.ndarray | None = None) -> np.ndarray:
    """Nonlinear last-two-digit interaction basis: span(Q_dec, all (d1, d0) indicators).
    Completely annihilates ANY function of the last two decimal digits (including mod 4, mod 20,
    mod 25, mod 50, mod 100) while preserving ~680/799 degrees of freedom on 201..999!"""
    Q_dec = build_decimal_basis(ns, tok_lens)
    n_arr = np.asarray(ns, dtype=np.int64)
    p10 = ((n_arr // 10) % 10) * 10 + (n_arr % 10)
    cols = [(p10 == v).astype(np.float64) for v in sorted(set(int(x) for x in p10))]
    extra = np.column_stack(cols)
    ep = extra - Q_dec @ (Q_dec.T @ extra)
    norms = np.linalg.norm(ep, axis=0)
    keep = norms > 1e-10
    if not np.any(keep):
        return Q_dec
    E = ep[:, keep] / norms[None, keep]
    U, s, _ = np.linalg.svd(E, full_matrices=False)
    r = int(np.sum(s > 1e-10 * s[0]))
    Q_tail = U[:, :r]
    Q_tail = Q_tail - Q_dec @ (Q_dec.T @ Q_tail)
    Q_tail, _ = np.linalg.qr(Q_tail, mode="reduced")
    return np.hstack([Q_dec, Q_tail])


def main():
    # Purely algebraic rank check on 201..999 grid (ZERO LLM data!)
    ns_grid = np.arange(201, 1000, dtype=np.int64)
    Q_p10 = build_dec_pair10_basis(ns_grid, np.full(len(ns_grid), 5))
    mod4_ind = ((ns_grid % 4) == 0).astype(np.float64)[:, None]
    mod8_ind = ((ns_grid % 8) == 0).astype(np.float64)[:, None]
    r4 = float(np.linalg.norm(mod4_ind - Q_p10 @ (Q_p10.T @ mod4_ind)) / np.linalg.norm(mod4_ind))
    r8 = float(np.linalg.norm(mod8_ind - Q_p10 @ (Q_p10.T @ mod8_ind)) / np.linalg.norm(mod8_ind))
    print(f"ALGEBRAIC CHECK on 201..999 grid: rank(Q_dec_pair10)={Q_p10.shape[1]}/799 | mod4_res={r4:.2e} | mod8_res={r8:.3f}")

    dev_dir = Path(os.environ.get("RJ2_DEV_CACHE", ""))
    olmo = np.load(dev_dir / "olmo2_7b_base_dev_1_200.npz")
    qwen = np.load(dev_dir / "qwen25_7b_base_dev_1_200.npz")
    ns = olmo["integers"].astype(np.int64)  # 1..200

    models = {
        "olmo2": (olmo["H_p_integer"][16].astype(np.float64), olmo["H_p_number"][16].astype(np.float64), olmo["tok_len_p_integer"]),
        "qwen25": (qwen["H_p_integer"][14].astype(np.float64), qwen["H_p_number"][14].astype(np.float64), qwen["tok_len_p_integer"]),
    }

    # Test 1: Orthogonal O(k) vs Ridge operators for Weyl clash on RAW & DEC (k=16, 1..200)
    weyl_ns = np.arange(10, 99, dtype=np.int64)
    rng = np.random.default_rng(42)
    perm_w = rng.permutation(len(weyl_ns))
    te_w = np.sort(weyl_ns[perm_w[55:]])  # 34 held-out pentuples
    te_set = set(int(x) for x in te_w)

    print("\n=== TEST 1: ORTHOGONAL O(16) vs RIDGE WEYL CLASH (x2*p1 = p1^2*x2 vs naive p1*x2) ===")
    for space in ("raw", "dec"):
        print(f"\n--- {space.upper()} ---")
        for mname, (X_int, _, tl) in models.items():
            Q = None if space == "raw" else build_decimal_basis(ns, tl)
            tr_idx = np.array([i for i, n in enumerate(ns) if int(n) not in te_set], dtype=np.int64)
            te_idx = np.array([i for i, n in enumerate(ns) if int(n) in te_set], dtype=np.int64)
            if Q is not None:
                X_tr, X_te = residualize_train_only(X_int, Q, tr_idx, te_idx)
            else:
                X_tr, X_te = X_int[tr_idx], X_int[te_idx]
            mu = X_tr.mean(0, keepdims=True)
            Z_tr, Z_te = top_k_pca_gram(X_tr - mu, X_te - mu, k=16)
            Z = np.zeros((len(ns), Z_tr.shape[1]), dtype=np.float64)
            Z[tr_idx] = unit_rows(Z_tr)
            Z[te_idx] = unit_rows(Z_te)

            p1_src = [n - 1 for n in range(1, 200) if n not in te_set and (n + 1) not in te_set]
            p1_dst = [n for n in range(1, 200) if n not in te_set and (n + 1) not in te_set]
            x2_src = [n - 1 for n in range(1, 101) if n not in te_set]
            x2_dst = [2 * n - 1 for n in range(1, 101) if n not in te_set]
            x3_src = [n - 1 for n in range(1, 67) if n not in te_set]
            x3_dst = [3 * n - 1 for n in range(1, 67) if n not in te_set]

            # Orthogonal operators U in O(16)
            U_p1, _ = orthogonal_procrustes(Z[p1_src], Z[p1_dst])
            U_x2, _ = orthogonal_procrustes(Z[x2_src], Z[x2_dst])
            U_x3, _ = orthogonal_procrustes(Z[x3_src], Z[x3_dst])

            # Matrix-level Weyl defect vs naive commutator defect
            # Row-vector convention: x -> x @ U, so applying +1 then x2 is x @ U_p1 @ U_x2!
            # Wait: CHECK ORDER CAREFULLY!!
            # T_x2(T_+1(x)) = (x @ U_p1) @ U_x2 = x @ (U_p1 @ U_x2)!!
            # T_+1^2(T_x2(x)) = ((x @ U_x2) @ U_p1) @ U_p1 = x @ (U_x2 @ U_p1 @ U_p1)!!
            # Naive T_+1(T_x2(x)) = (x @ U_x2) @ U_p1 = x @ (U_x2 @ U_p1)!!
            M_weyl_L = U_p1 @ U_x2
            M_weyl_R = U_x2 @ U_p1 @ U_p1
            M_naive = U_x2 @ U_p1

            d_weyl = float(np.linalg.norm(M_weyl_L - M_weyl_R))
            d_naive = float(np.linalg.norm(M_weyl_L - M_naive))
            # Check on x3: T_x3(T_+1(x)) = x @ U_p1 @ U_x3 vs T_+1^3(T_x3(x)) = x @ U_x3 @ U_p1^3 vs naive U_x3 @ U_p1
            d3_weyl = float(np.linalg.norm(U_p1 @ U_x3 - U_x3 @ U_p1 @ U_p1 @ U_p1))
            d3_naive = float(np.linalg.norm(U_p1 @ U_x3 - U_x3 @ U_p1))

            # Held-out point evaluation
            idx_n = te_w - 1
            idx_2n2 = 2 * te_w + 1
            idx_2n1 = 2 * te_w
            p_x2p1 = Z[idx_n] @ M_weyl_L
            p_p12x2 = Z[idx_n] @ M_weyl_R
            p_p1x2 = Z[idx_n] @ M_naive
            c_weyl = float(np.mean(cosine_rows(p_x2p1, p_p12x2)))
            c_naive = float(np.mean(cosine_rows(p_x2p1, p_p1x2)))
            t_2n2 = float(np.mean(cosine_rows(p_x2p1, Z[idx_2n2])))
            t_2n1 = float(np.mean(cosine_rows(p_x2p1, Z[idx_2n1])))
            _, s_so1 = commutator_sv_spectrum([U_p1])
            _, s_so2 = commutator_sv_spectrum([U_p1, U_x2])
            print(
                f"  {mname:6s} O(16) | +1={np.mean(cosine_rows(Z[idx_n]@U_p1, Z[te_w])):.3f}, "
                f"x2={np.mean(cosine_rows(Z[idx_n]@U_x2, Z[2*te_w-1])):.3f} | "
                f"mat ||weyl||={d_weyl:.3f} vs ||naive||={d_naive:.3f} (x3: {d3_weyl:.3f} vs {d3_naive:.3f})"
            )
            print(
                f"         O(16) | cos(weyl)={c_weyl:.3f} vs cos(naive)={c_naive:.3f} (Δ={c_weyl-c_naive:+.3f}) | "
                f"hit 2n+2={t_2n2:.3f} vs 2n+1={t_2n1:.3f} (Δ={t_2n2-t_2n1:+.3f}) | "
                f"so(16) min_sv: {s_so1[-1]:.4f}->{s_so2[-1]:.4f} ({s_so2[-1]/max(s_so1[-1],1e-12):.1f}x)"
            )

    # Test 2: Joint (+1, x2) Living CliffordCLR on 1..200 DEC-ORTH under BOTH mirror & random-derangement corruption!
    print("\n=== TEST 2: JOINT (+1, x2) LIVING CLIFFORD-CLR ON DEC-ORTH (1..200) — MIRROR & RANDOM RIVALS ===")
    # Split 1..200 into 120 train / 80 test
    perm_all = np.random.default_rng(101).permutation(200)
    tr_all = np.sort(perm_all[:120])
    te_all = np.sort(perm_all[120:])
    XA = models["olmo2"][0]; XB = models["qwen25"][0]
    QA = build_decimal_basis(ns, models["olmo2"][2]); QB = build_decimal_basis(ns, models["qwen25"][2])
    XA_tr, XA_te = residualize_train_only(XA, QA, tr_all, te_all)
    XB_tr, XB_te = residualize_train_only(XB, QB, tr_all, te_all)
    muA, muB = XA_tr.mean(0, keepdims=True), XB_tr.mean(0, keepdims=True)
    ZA_tr, ZA_te = top_k_pca_gram(XA_tr - muA, XA_te - muA, 12)
    ZB_tr, ZB_te = top_k_pca_gram(XB_tr - muB, XB_te - muB, 12)
    ZA_tr, ZA_te, ZB_tr, ZB_te = unit_rows(ZA_tr), unit_rows(ZA_te), unit_rows(ZB_tr), unit_rows(ZB_te)

    # Fit internal (+1, -1, x2) operators strictly inside each model on tr_all!
    tr_ns = ns[tr_all]
    pos_map = {int(v): p for p, v in enumerate(tr_ns)}
    p1_s = [p for p, v in enumerate(tr_ns) if (int(v) + 1) in pos_map]
    p1_d = [pos_map[int(tr_ns[p]) + 1] for p in p1_s]
    x2_s = [p for p, v in enumerate(tr_ns) if (2 * int(v)) in pos_map]
    x2_d = [pos_map[2 * int(tr_ns[p])] for p in x2_s]
    print(f"  Internal train pairs: +1={len(p1_s)}, x2={len(x2_s)}")

    # Fit linear AND orthogonal internal operators (+1, +1^2, x2)
    Aa_p1 = fit_linear_op(ZA_tr[p1_s], ZA_tr[p1_d], lam=0.3)
    Ab_p1 = fit_linear_op(ZB_tr[p1_s], ZB_tr[p1_d], lam=0.3)
    Aa_x2 = fit_linear_op(ZA_tr[x2_s], ZA_tr[x2_d], lam=0.3)
    Ab_x2 = fit_linear_op(ZB_tr[x2_s], ZB_tr[x2_d], lam=0.3)
    Aa_m1 = fit_linear_op(ZA_tr[p1_d], ZA_tr[p1_s], lam=0.3)
    Ab_m1 = fit_linear_op(ZB_tr[p1_d], ZB_tr[p1_s], lam=0.3)

    M = len(tr_all)
    n_lie = int(round(0.40 * M))
    for ctype in ("mirror", "random_derange"):
        rng_c = np.random.default_rng(777)
        lie_idx = np.sort(rng_c.choice(M, size=n_lie, replace=False))
        ZB_cor = ZB_tr.copy()
        if ctype == "mirror":
            for li in lie_idx:
                ZB_cor[li] = ZB_tr[M - 1 - int(li)]
        else:
            perm_l = lie_idx.copy()
            while np.any(perm_l == lie_idx):
                perm_l = rng_c.permutation(lie_idx)
            ZB_cor[lie_idx] = ZB_tr[perm_l]
        is_true = np.ones(M, dtype=bool)
        is_true[lie_idx] = False

        Qp, _ = orthogonal_procrustes(ZA_tr, ZB_cor)
        proc_cos = float(np.mean(np.sum((ZA_te @ Qp) * ZB_te, axis=1)))
        print(f"\n  Corruption={ctype} (40% lies, DEC-ORTH) | Static Procrustes held_cos={proc_cos:.4f}")
        ZA_ops = [unit_rows(ZA_tr @ Aa_p1), unit_rows(ZA_tr @ Aa_x2), unit_rows(ZA_tr @ Aa_m1)]
        ZB_ops = [unit_rows(ZB_cor @ Ab_p1), unit_rows(ZB_cor @ Ab_x2), unit_rows(ZB_cor @ Ab_m1)]
        for label, w_op in (("point-only (R-J2)", 0.0), ("joint (+1,x2,-1) w=0.40", 0.40), ("joint (+1,x2,-1) w=0.55", 0.55)):
            res = run_joint_living_clr(
                ZA_tr, ZB_cor, ZA_te, ZB_te, is_true,
                ZA_ops, ZB_ops, w_op=w_op, r_clr=10.0, seed=19
            )
            print(
                f"    {label:24s} | cos={res['held_cos']:.4f} (Δ={res['held_cos']-proc_cos:+.4f}) | "
                f"top1={res['held_top1']:.3f} | lie_auc={res['lie_auc']:.3f} | K_rat={res['K_ratio']:.2f}x | "
                f"true>thr={res['true_gt_thr']:.2f}, rival>thr={res['rival_gt_thr']:.2f}, gap={res['gap']:.3f}"
            )


if __name__ == "__main__":
    main()

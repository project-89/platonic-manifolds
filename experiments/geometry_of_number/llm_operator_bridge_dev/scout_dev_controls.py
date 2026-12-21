"""Quick DEV-only (1..200) diagnostic checking:
1. Commuting shift control {+1, +2} / {+1, +10} vs Non-commuting Weyl pair {+1, x2} commutator & so(k) gap.
2. Why DEC-ORTH Weyl vs RAW Weyl behaves differently (testing x2 vs x3 + ridge vs O(k) + norm-preserving).
3. Joint operator living CliffordCLR on 100..200 DEC-ORTH under BOTH mirror & random derangement + exact
   two-path O(D) equivariance verification (det=+1 and det=-1).
4. Nonlinear digit-pair control Q_dec_pair10 on DEV 1..200 for Qwen2.5 & OLMo-2 (mult-4,7,8,11,13 & cop30).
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
    coprime30_wave_sieve_eval,
    residualize_and_unit,
    residualize_train_only,
    subharmonic_mult_clustering,
    top_k_pca_gram,
    unit_rows,
)
from experiments.geometry_of_number.llm_operator_bridge_dev.scout_dev_1_200 import (
    commutator_sv_spectrum,
    cosine_rows,
    fit_linear_op,
    run_joint_living_clr,
)
from experiments.geometry_of_number.llm_operator_bridge_dev.scout_dev_deep import build_dec_pair10_basis


def main():
    dev_dir = Path(os.environ.get("RJ2_DEV_CACHE", ""))
    olmo = np.load(dev_dir / "olmo2_7b_base_dev_1_200.npz")
    qwen = np.load(dev_dir / "qwen25_7b_base_dev_1_200.npz")
    ns = olmo["integers"].astype(np.int64)  # 1..200

    models = {
        "olmo2": (olmo["H_p_integer"][16].astype(np.float64), olmo["tok_len_p_integer"]),
        "qwen25": (qwen["H_p_integer"][14].astype(np.float64), qwen["tok_len_p_integer"]),
    }

    print("=== 1. COMMUTING {+1, +2} / {+1, +10} vs NON-COMMUTING WEYL {+1, x2} / {+1, x3} ON DEV 1..200 ===")
    for space in ("raw", "dec"):
        print(f"\n--- {space.upper()} (k=16) ---")
        for mname, (X, tl) in models.items():
            if space == "dec":
                Q = build_decimal_basis(ns, tl)
                Xp = X - Q @ (Q.T @ X)
            else:
                Xp = X
            mu = Xp.mean(0, keepdims=True)
            Z, _ = top_k_pca_gram(Xp - mu, Xp[:2] - mu, k=16)
            Z = unit_rows(Z)

            # Fit both O(16) and ridge operators
            U_p1, _ = orthogonal_procrustes(Z[:-1], Z[1:])
            U_p2, _ = orthogonal_procrustes(Z[:-2], Z[2:])
            U_p10, _ = orthogonal_procrustes(Z[:-10], Z[10:])
            U_x2, _ = orthogonal_procrustes(Z[:100], Z[1:200:2])
            U_x3, _ = orthogonal_procrustes(Z[:66], Z[2:198:3])

            A_p1 = fit_linear_op(Z[:-1], Z[1:], lam=0.3)
            A_p2 = fit_linear_op(Z[:-2], Z[2:], lam=0.3)
            A_p10 = fit_linear_op(Z[:-10], Z[10:], lam=0.3)
            A_x2 = fit_linear_op(Z[:100], Z[1:200:2], lam=0.3)
            A_x3 = fit_linear_op(Z[:66], Z[2:198:3], lam=0.3)

            # Commutator norms ||[A, B]||_F normalized by ||A|| ||B||
            def rel_comm(M1, M2):
                return float(np.linalg.norm(M1 @ M2 - M2 @ M1) / max(np.linalg.norm(M1) * np.linalg.norm(M2), 1e-12))

            # Weyl defect normalized: ||A_p1 A_x2 - A_x2 A_p1^2|| vs ||A_p1 A_x2 - A_x2 A_p1||
            def rel_weyl2(Ap1, Ax2):
                num_w = np.linalg.norm(Ap1 @ Ax2 - Ax2 @ (Ap1 @ Ap1))
                num_c = np.linalg.norm(Ap1 @ Ax2 - Ax2 @ Ap1)
                den = max(np.linalg.norm(Ap1 @ Ax2), 1e-12)
                return float(num_w / den), float(num_c / den)

            _, sv_p1 = commutator_sv_spectrum([U_p1])
            _, sv_p1_p2 = commutator_sv_spectrum([U_p1, U_p2])
            _, sv_p1_p10 = commutator_sv_spectrum([U_p1, U_p10])
            _, sv_p1_x2 = commutator_sv_spectrum([U_p1, U_x2])
            _, sv_p1_x3 = commutator_sv_spectrum([U_p1, U_x3])

            rw_o, rc_o = rel_weyl2(U_p1, U_x2)
            rw_r, rc_r = rel_weyl2(A_p1, A_x2)
            print(
                f"  {mname:6s} | O(16) rel_comm: [+1,+2]={rel_comm(U_p1,U_p2):.3f}, [+1,+10]={rel_comm(U_p1,U_p10):.3f} "
                f"vs [+1,x2]={rel_comm(U_p1,U_x2):.3f}, [+1,x3]={rel_comm(U_p1,U_x3):.3f}"
            )
            print(
                f"         | Ridge rel_comm: [+1,+2]={rel_comm(A_p1,A_p2):.3f}, [+1,+10]={rel_comm(A_p1,A_p10):.3f} "
                f"vs [+1,x2]={rel_comm(A_p1,A_x2):.3f}, [+1,x3]={rel_comm(A_p1,A_x3):.3f}"
            )
            print(
                f"         | so(16) min_sv: +1={sv_p1[-1]:.4f} | {{+1,+2}}={sv_p1_p2[-1]:.4f} | "
                f"{{+1,+10}}={sv_p1_p10[-1]:.4f} | {{+1,x2}}={sv_p1_x2[-1]:.4f} | {{+1,x3}}={sv_p1_x3[-1]:.4f}"
            )
            print(
                f"         | matrix Weyl/comm: O(16) weyl={rw_o:.3f} vs comm={rc_o:.3f} | "
                f"Ridge weyl={rw_r:.3f} vs comm={rc_r:.3f}"
            )

    print("\n=== 2. NONLINEAR DIGIT-PAIR CONTROL Q_dec_pair10 ON DEV 1..200 (100/200 free dims) ===")
    for mname, (X, tl) in models.items():
        Q_dec = build_decimal_basis(ns, tl)
        Q_p10 = build_dec_pair10_basis(ns, tl)
        Xu_dec, _, _ = residualize_and_unit(X, Q_dec)
        Xu_p10, _, _ = residualize_and_unit(X, Q_p10)
        sub_dec = subharmonic_mult_clustering(Xu_dec, ns, moduli=(4, 7, 8, 11, 13), n_perm=499, seed=1)
        sub_p10 = subharmonic_mult_clustering(Xu_p10, ns, moduli=(4, 7, 8, 11, 13), n_perm=499, seed=1)
        cop_dec = coprime30_wave_sieve_eval(Xu_dec, ns, n_perm=499, seed=1)
        cop_p10 = coprime30_wave_sieve_eval(Xu_p10, ns, n_perm=499, seed=1)
        print(f"  {mname:6s} DEC    (rank={Q_dec.shape[1]:3d}): m4={sub_dec['4']['diff']:+.3f}, m8={sub_dec['8']['diff']:+.3f}, m7={sub_dec['7']['diff']:+.3f}, m11={sub_dec['11']['diff']:+.3f}, m13={sub_dec['13']['diff']:+.3f} | cop30_all={cop_dec['auroc_all']:.3f}, nsq={cop_dec['auroc_nonsq']:.3f}")
        print(f"  {mname:6s} PAIR10 (rank={Q_p10.shape[1]:3d}): m4={sub_p10['4']['diff']:+.3f}, m8={sub_p10['8']['diff']:+.3f}, m7={sub_p10['7']['diff']:+.3f}, m11={sub_p10['11']['diff']:+.3f}, m13={sub_p10['13']['diff']:+.3f} | cop30_all={cop_p10['auroc_all']:.3f}, nsq={cop_p10['auroc_nonsq']:.3f}")

    print("\n=== 3. EXACT TWO-PATH O(12) EQUIVARIANCE ON REAL DEV LLM LIVING CLIFFORD-CLR (det=+1 & det=-1) ===")
    idx3 = np.arange(99, 200, dtype=np.int64)
    ns3 = ns[idx3]
    XA3, tlA = models["olmo2"][0][idx3], models["olmo2"][1][idx3]
    XB3, tlB = models["qwen25"][0][idx3], models["qwen25"][1][idx3]
    QA3, QB3 = build_decimal_basis(ns3, tlA), build_decimal_basis(ns3, tlB)
    tr3, te3 = np.arange(0, 60), np.arange(60, 101)
    XA_tr, XA_te = residualize_train_only(XA3, QA3, tr3, te3)
    XB_tr, XB_te = residualize_train_only(XB3, QB3, tr3, te3)
    muA, muB = XA_tr.mean(0, keepdims=True), XB_tr.mean(0, keepdims=True)
    ZA_tr, ZA_te = top_k_pca_gram(XA_tr - muA, XA_te - muA, 12)
    ZB_tr, ZB_te = top_k_pca_gram(XB_tr - muB, XB_te - muB, 12)
    ZA_tr, ZA_te, ZB_tr, ZB_te = unit_rows(ZA_tr), unit_rows(ZA_te), unit_rows(ZB_tr), unit_rows(ZB_te)

    # Check exact two-path equivariance of joint living ODE for fixed R0 -> U^T R0 V under ZA -> ZA U, ZB -> ZB V!
    from experiments.geometry_of_number.llm_prime_microscope.physics import cayley_so
    from experiments.geometry_of_number.prime_ladder_phase.physics import bessel_r0, clr_cost_exact, clr_cost_slope

    Aa = fit_linear_op(ZA_tr[:-1], ZA_tr[1:], lam=0.3)
    Ab = fit_linear_op(ZB_tr[:-1], ZB_tr[1:], lam=0.3)
    vA = unit_rows(ZA_tr @ Aa)
    vB = unit_rows(ZB_tr @ Ab)

    def run_single_traj(za, zb, va, vb, R0, K0, w_op=0.35, r_clr=10.0, T_end=8.0, dt=0.02):
        M = za.shape[0]
        R, K = R0.copy(), K0.copy()
        def f_step(Rm, Km):
            c = (1.0 - w_op) * np.sum((za @ Rm) * zb, axis=1) + w_op * np.sum((va @ Rm) * vb, axis=1)
            G = ((1.0 - w_op) * (za.T @ (Km[:, None] * zb)) + w_op * (va.T @ (Km[:, None] * vb))) / float(M)
            A = Rm.T @ G
            xi = 0.5 * (A - A.T)
            dK = 0.8 * (c * bessel_r0(Km) - 2.0 * Km / r_clr)
            return xi, dK
        for _ in range(int(round(T_end / dt))):
            xi1, dK1 = f_step(R, K)
            Rm = R @ cayley_so(0.5 * dt * 2.5 * xi1)
            Km = K + 0.5 * dt * dK1
            xi2, dK2 = f_step(Rm, Km)
            R = R @ cayley_so(dt * 2.5 * xi2)
            K = K + dt * dK2
        return R, K

    rng_eq = np.random.default_rng(1234)
    S0 = rng_eq.normal(0, 0.4, (12, 12)); R0 = cayley_so(0.5 * (S0 - S0.T))
    K0 = np.full(len(tr3), 0.6)
    R_base, K_base = run_single_traj(ZA_tr, ZB_tr, vA, vB, R0, K0)

    for det_sign in (+1.0, -1.0):
        Ua, _ = np.linalg.qr(rng_eq.normal(size=(12, 12)))
        Ub, _ = np.linalg.qr(rng_eq.normal(size=(12, 12)))
        if np.linalg.det(Ua) < 0: Ua[:, 0] *= -1.0
        if np.linalg.det(Ub) * det_sign < 0: Ub[:, 0] *= -1.0
        # Notice: if ZA' = ZA Ua, ZB' = ZB Ub, then A'_a = Ua^T Aa Ua, A'_b = Ub^T Ab Ub => vA' = vA Ua, vB' = vB Ub!
        # And R'_0 = Ua^T R0 Ub (in O(12) with det = det_sign; for SO(12) keep det(Ua)=det(Ub)=det_sign so det(R'_0)=+1!)
        if det_sign < 0:
            Ua[:, 0] *= -1.0  # Both Ua, Ub in O^-(12) => Ua^T R0 Ub in SO(12)!
        R_rot, K_rot = run_single_traj(ZA_tr @ Ua, ZB_tr @ Ub, vA @ Ua, vB @ Ub, Ua.T @ R0 @ Ub, K0)
        err_R = float(np.max(np.abs(R_rot - Ua.T @ R_base @ Ub)))
        err_K = float(np.max(np.abs(K_rot - K_base)))
        print(f"  Two-path O(12) equivariance (det(Ua)=det(Ub)={det_sign:+.0f}): max|R'-Ua^T R Ub|={err_R:.2e}, max|K'-K|={err_K:.2e}")


if __name__ == "__main__":
    main()

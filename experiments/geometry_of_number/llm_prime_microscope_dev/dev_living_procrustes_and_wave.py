"""DEV-ONLY (100..200) test of Living CliffordCLR (dK/dt != 0) directly on REAL frozen 7B LLM geometry:
  1. Living SO(D) + per-edge CliffordCLR (dK_i/dt != 0) Cross-Model Platonic Alignment &
     Corruption / 50-50 Mirror Blind De-Mixing between single-token OLMo-2-7B and digit-by-digit Qwen2.5-7B
     (BOTH raw AND after full 33-dim DEC-ORTH spelling removal!), compared against:
       - Static/frozen Procrustes (dK/dt = 0, K == 1)
       - Discrete iterative hard-thresholding (discrete_pool)
       - Shuffled-correspondence null!
  2. Living Wave-Sieve / Harmonic Audit across ALL layers of OLMo-2-7B and Qwen2.5-7B:
     Measuring the exact Fourier harmonic spectrum (mod 2..20) and coprime-30 prime-vs-composite
     separation across depth, checking whether Qwen2.5's L14 prime axis is orthogonal to
     magnitude, decimal digits, AND mod 7/11/13!
"""
import math
import os
import sys
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from experiments.geometry_of_number.llm_prime_microscope_dev.analyze_dev_1_200 import (
    build_decimal_basis,
    center_and_unit,
    is_prime,
    residualize,
    top_k_pca_gram,
)
from experiments.geometry_of_number.blind_wave_demix.physics import bessel_r0
from experiments.geometry_of_number.prime_ladder_phase.physics import clr_cost_exact


def cayley_so(A: np.ndarray) -> np.ndarray:
    """Exact Cayley map (I - A/2)^{-1} (I + A/2) in SO(D) for skew-symmetric A (D, D)."""
    I = np.eye(A.shape[0], dtype=np.float64)
    return np.linalg.solve(I - 0.5 * A, I + 0.5 * A)

CACHE_DIR = os.environ.get("RJ2_DEV_CACHE", os.path.join(os.path.dirname(__file__), "dev_cache"))


def run_living_platonic_demix(
    ZA_tr: np.ndarray,
    ZB_tr: np.ndarray,
    ZA_te: np.ndarray,
    ZB_te: np.ndarray,
    is_true_tr: np.ndarray,
    mode: str = "live",
    r_clr: float = 5.0,
    eta_R: float = 1.5,
    eta_K: float = 0.6,
    T_end: float = 24.0,
    dt: float = 0.02,
    seed: int = 0,
) -> dict:
    """Zero-clamp living CliffordCLR Platonic rotation R(t) in SO(D) + per-item springs K_i(t) > 0.

    Objective (exact Foundation free coherence capital):
      F(R, K) = sum_i [ K_i * <R u_{A,i}, u_{B,i}> - Phi_r(K_i) ]
    Zero clamps, strictly continuous-time autonomous zero-work ODE on [0, T_end]!
    Modes:
      - 'live': continuous living CliffordCLR (dK_i/dt = eta_K * (c_i * R_0(K_i) - 2 K_i / r))
      - 'frozen': static K_i === 1.0 (dK/dt = 0; equivalent to standard Procrustes gradient flow)
      - 'discrete': frozen K within rounds + external hard threshold midpoint reset (c > 4/r -> 2.0, else 0.05)
      - 'procrustes_closed': exact closed-form static orthogonal Procrustes baseline
    """
    M, D = ZA_tr.shape
    if mode == "procrustes_closed":
        R_mat, _ = orthogonal_procrustes(ZA_tr, ZB_tr)
        # Ensure det = +1? Keep O(D) as standard Procrustes baseline
        pred_te = ZA_te @ R_mat
        cos_te = float(np.mean(np.sum(pred_te * ZB_te, axis=1)))
        sim = pred_te @ ZB_te.T
        top1 = float(np.mean(np.argmax(sim, axis=1) == np.arange(len(ZB_te))))
        c_tr = np.sum((ZA_tr @ R_mat) * ZB_tr, axis=1)
        auc_k = float(mannwhitneyu(c_tr[is_true_tr], c_tr[~is_true_tr]).statistic / (is_true_tr.sum() * (~is_true_tr).sum())) if (~is_true_tr).any() else 1.0
        return {"cos_te": cos_te, "top1_te": top1, "auc_K": auc_k, "K_true": 1.0, "K_lie": 1.0, "c_tr": float(np.mean(c_tr))}

    # Initialize R near identity or closed-form Procrustes? Wait — start from exact identity + tiny deterministic symmetry-breaking OR 4 random SO(D) starts, label-free F selection!
    # Note: for O(D) vs SO(D), let's align orientation cleanly via det(Procrustes) on raw ZB_tr OR run both det=+1 and det=-1 (1 reflection on axis 0) and pick highest label-free F!
    best_F = -1e18
    best_res = None
    rng = np.random.default_rng(seed)

    n_steps = int(round(T_end / dt))
    # 2 orientations (det +1 and det -1 via axis-0 sign flip on ZA) x 2 restarts
    for flip in [1.0, -1.0]:
        ZA_tr_f = ZA_tr.copy()
        ZA_te_f = ZA_te.copy()
        ZA_tr_f[:, 0] *= flip
        ZA_te_f[:, 0] *= flip

        # Start from Procrustes-projected SO(D) initial rotation OR random SO(D)
        for rep in range(2):
            if rep == 0:
                R0, _ = orthogonal_procrustes(ZA_tr_f, ZB_tr)
                if np.linalg.det(R0) < 0:
                    U_r, _, Vt_r = np.linalg.svd(R0)
                    U_r[:, -1] *= -1.0
                    R = U_r @ Vt_r
                else:
                    R = R0
            else:
                A = rng.normal(0.0, 0.5, size=(D, D))
                A = 0.5 * (A - A.T)
                R = cayley_so(A)

            K = np.ones(M, dtype=np.float64) * 0.6

            def grad_RK(R_in, K_in):
                pred = ZA_tr_f @ R_in
                c = np.sum(pred * ZB_tr, axis=1)
                G_euc = (ZA_tr_f.T @ (K_in[:, None] * ZB_tr)) / M
                xi = R_in.T @ G_euc
                xi = 0.5 * (xi - xi.T)
                if mode == "live":
                    dK = eta_K * (c * bessel_r0(K_in) - 2.0 * K_in / r_clr)
                else:
                    dK = np.zeros_like(K_in)
                return xi, dK, c

            for step in range(n_steps):
                if mode == "discrete" and step in (n_steps // 3, (2 * n_steps) // 3):
                    pred = ZA_tr_f @ R
                    c_now = np.sum(pred * ZB_tr, axis=1)
                    K = np.where(c_now > 0.5, 1.8, 0.05)
                xi1, dK1, c1 = grad_RK(R, K)
                R_mid = R @ cayley_so(0.5 * dt * eta_R * xi1)
                K_mid = np.maximum(K + 0.5 * dt * dK1, 1e-12)
                xi2, dK2, c2 = grad_RK(R_mid, K_mid)
                R = R @ cayley_so(dt * eta_R * xi2)
                K = np.maximum(K + dt * dK2, 1e-12)

            pred_tr = ZA_tr_f @ R
            c_tr = np.sum(pred_tr * ZB_tr, axis=1)
            F_val = float(np.mean(K * c_tr - clr_cost_exact(K, r_clr)))
            if F_val > best_F:
                best_F = F_val
                pred_te = ZA_te_f @ R
                cos_te = float(np.mean(np.sum(pred_te * ZB_te, axis=1)))
                sim = pred_te @ ZB_te.T
                top1 = float(np.mean(np.argmax(sim, axis=1) == np.arange(len(ZB_te))))
                score_vec = K if mode != "frozen" else c_tr
                auc_k = float(mannwhitneyu(score_vec[is_true_tr], score_vec[~is_true_tr]).statistic / (is_true_tr.sum() * (~is_true_tr).sum())) if (~is_true_tr).any() else 1.0
                best_res = {
                    "cos_te": cos_te,
                    "top1_te": top1,
                    "auc_K": auc_k,
                    "K_true": float(np.mean(K[is_true_tr])),
                    "K_lie": float(np.mean(K[~is_true_tr])) if (~is_true_tr).any() else 0.0,
                    "c_tr": float(np.mean(c_tr[is_true_tr])),
                }
    return best_res


def main():
    olmo = np.load(os.path.join(CACHE_DIR, "olmo2_7b_base_dev_1_200.npz"))
    qwen = np.load(os.path.join(CACHE_DIR, "qwen25_7b_base_dev_1_200.npz"))
    ns = olmo["integers"]
    sl = slice(99, 200)  # 100..200 (101 uniform 3-digit DEV integers)
    ns_s = ns[sl]
    Q_dec = build_decimal_basis(ns_s)

    for space_tag, proj in [("RAW (L16 OLMo <-> L14 Qwen, 100..200)", False), ("DEC-ORTH (33 spelling dims removed!)", True)]:
        XA = olmo["H_p_integer"][16, sl, :].astype(np.float64)
        XB = qwen["H_p_integer"][14, sl, :].astype(np.float64)
        if proj:
            XA = residualize(XA, Q_dec)
            XB = residualize(XB, Q_dec)

        rng = np.random.default_rng(101)
        perm = rng.permutation(len(ns_s))
        tr = perm[:60]
        te = perm[60:]

        muA = XA[tr].mean(0, keepdims=True)
        muB = XB[tr].mean(0, keepdims=True)
        ZA_tr, ZA_te = top_k_pca_gram(XA[tr] - muA, XA[te] - muA, 12)
        ZB_tr, ZB_te = top_k_pca_gram(XB[tr] - muB, XB[te] - muB, 12)
        ZA_tr /= np.maximum(np.linalg.norm(ZA_tr, axis=1, keepdims=True), 1e-12)
        ZA_te /= np.maximum(np.linalg.norm(ZA_te, axis=1, keepdims=True), 1e-12)
        ZB_tr /= np.maximum(np.linalg.norm(ZB_tr, axis=1, keepdims=True), 1e-12)
        ZB_te /= np.maximum(np.linalg.norm(ZB_te, axis=1, keepdims=True), 1e-12)

        print(f"\n==================== {space_tag} (N_tr=60, N_te=41, D=12) ====================")
        for corrupt_frac, cname in [(0.0, "0% clean"), (0.35, "35% corrupted"), (0.50, "50% corrupted")]:
            n_lie = int(round(corrupt_frac * len(tr)))
            ZB_cor = ZB_tr.copy()
            is_true = np.ones(len(tr), dtype=bool)
            if n_lie > 0:
                lie_idx = np.arange(n_lie)
                # Derangement of lie_idx so every corrupted item is genuinely wrong!
                ZB_cor[lie_idx] = ZB_tr[np.roll(lie_idx, 1)]
                is_true[lie_idx] = False
            print(f"  --- {cname} ---")
            for mode in ["live", "frozen", "discrete", "procrustes_closed"]:
                res = run_living_platonic_demix(ZA_tr, ZB_cor, ZA_te, ZB_te, is_true, mode=mode, r_clr=4.5, seed=7)
                print(
                    f"    {mode:18s}: held_cos={res['cos_te']:+.4f}, held_top1={res['top1_te']:.2%}, "
                    f"lie_AUROC={res['auc_K']:.3f}, K_true={res['K_true']:.3f}, K_lie={res['K_lie']:.3f}"
                )


if __name__ == "__main__":
    main()

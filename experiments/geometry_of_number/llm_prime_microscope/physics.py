"""Zero-clamp living CliffordCLR SO(D) cross-model Platonic alignment physics for Experiment R-J2.

Uses the numerical evaluation (quadrature + small-argument series) of the exact Foundation
Bessel ratio R_0(K) and exact CLR cost law Phi_r(K) from `prime_ladder_phase/physics.py`
(untouched locked bundle).
Autonomous zero-work continuous-time flow on (R in SO(D), K in R_{>0}^M):
    F(R, K) = (1 / M) * sum_i [ K_i * <u_{A,i} R, u_{B,i}> - Phi_r(K_i) ]
    dR / dt = eta_R * R * xi_grad,   xi_grad = 0.5 * (R^T G_euc - G_euc^T R) in so(D)
    dK_i/dt = eta_K * (c_i * R_0(K_i) - 2 * K_i / r)
with exact Cayley midpoint RK2 integration preserving R^T R = I and det(R) = +1 to ~1e-15.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import mannwhitneyu

from experiments.geometry_of_number.prime_ladder_phase.physics import (
    bessel_r0,
    clr_cost_exact,
    clr_cost_slope,
)


def cayley_so(A: np.ndarray) -> np.ndarray:
    """Exact Cayley retraction (I - A/2)^{-1} (I + A/2) in SO(D) for skew-symmetric A (D, D)."""
    I = np.eye(A.shape[0], dtype=np.float64)
    return np.linalg.solve(I - 0.5 * A, I + 0.5 * A)


def project_so_nearest(M_mat: np.ndarray) -> np.ndarray:
    """Nearest special orthogonal matrix in SO(D) (det = +1) via SVD."""
    U, _, Vt = np.linalg.svd(M_mat)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def eval_living_F_and_rate(
    ZA: np.ndarray,
    ZB: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    r_clr: float,
    eta_R: float,
    eta_K: float,
    living_K: bool = True,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact free coherence capital F, exact continuous-time Lyapunov rate dF/dt,
    skew-symmetric Riemannian gradient xi_grad, CLR drift dK, and per-item cosines c."""
    M = ZA.shape[0]
    pred = ZA @ R
    c = np.sum(pred * ZB, axis=1)
    phi = clr_cost_exact(K, r_clr)
    F_val = float(np.mean(K * c - phi))

    G_euc = (ZA.T @ (K[:, None] * ZB)) / float(M)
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


def integrate_living_trajectory(
    ZA: np.ndarray,
    ZB: np.ndarray,
    R_init: np.ndarray,
    K_init: np.ndarray,
    mode: str,
    r_clr: float,
    eta_R: float = 2.5,
    eta_K: float = 0.8,
    T_end: float = 32.0,
    dt: float = 0.02,
) -> Dict[str, object]:
    """Integrate (R(t), K(t)) under RK2 midpoint with exact Cayley SO(D) retraction."""
    R = R_init.copy()
    K = K_init.copy()
    living_K = mode == "live"
    n_steps = int(round(T_end / dt))
    if abs(n_steps * dt - T_end) > 1e-9:
        raise ValueError(f"T_end={T_end} must be an exact multiple of dt={dt}")

    F_prev, rate_prev, _, _, _ = eval_living_F_and_rate(ZA, ZB, R, K, r_clr, eta_R, eta_K, living_K=living_K)
    F_start = F_prev
    integral_rate = 0.0
    min_dF = float("inf")
    min_K = float(np.min(K))
    max_ortho_err = 0.0
    max_det_err = 0.0
    external_interventions = 0

    # Discrete midpoint threshold schedule matches 4/r exactly!
    thresh_disc = 4.0 / r_clr

    for step in range(n_steps):
        if mode == "discrete" and step in (n_steps // 3, (2 * n_steps) // 3):
            c_now = np.sum((ZA @ R) * ZB, axis=1)
            K = np.where(c_now > thresh_disc, 1.8, 0.05)
            external_interventions += 1

        _, _, xi1, dK1, _ = eval_living_F_and_rate(ZA, ZB, R, K, r_clr, eta_R, eta_K, living_K=living_K)
        R_mid = R @ cayley_so(0.5 * dt * eta_R * xi1)
        K_mid = K + 0.5 * dt * dK1
        if float(np.min(K_mid)) <= 0.0:
            raise RuntimeError(f"Non-positive midpoint spring K_mid={float(np.min(K_mid))}")

        _, _, xi2, dK2, _ = eval_living_F_and_rate(ZA, ZB, R_mid, K_mid, r_clr, eta_R, eta_K, living_K=living_K)
        R = R @ cayley_so(dt * eta_R * xi2)
        K = K + dt * dK2
        k_lo = float(np.min(K))
        if k_lo <= 0.0:
            raise RuntimeError(f"Non-positive spring K={k_lo}")
        if k_lo < min_K:
            min_K = k_lo

        F_now, rate_now, _, _, _ = eval_living_F_and_rate(ZA, ZB, R, K, r_clr, eta_R, eta_K, living_K=living_K)
        if mode != "discrete":
            dF = F_now - F_prev
            if dF < min_dF:
                min_dF = dF
            integral_rate += 0.5 * dt * (rate_prev + rate_now)
        F_prev = F_now
        rate_prev = rate_now

        if step % 200 == 0 or step == n_steps - 1:
            o_err = float(np.max(np.abs(R.T @ R - np.eye(R.shape[0]))))
            d_err = abs(float(np.linalg.det(R)) - 1.0)
            if o_err > max_ortho_err:
                max_ortho_err = o_err
            if d_err > max_det_err:
                max_det_err = d_err

    balance_err = abs((F_prev - F_start) - integral_rate) if mode != "discrete" else 0.0
    return {
        "R": R,
        "K": K,
        "F_start": F_start,
        "F_end": F_prev,
        "integral_rate": integral_rate,
        "balance_err": balance_err,
        "min_dF": min_dF if mode != "discrete" else 0.0,
        "min_K": min_K,
        "max_ortho_err": max_ortho_err,
        "max_det_err": max_det_err,
        "external_interventions": external_interventions,
        # Structural autonomous-mode declaration: exact 0.0 iff no clamp/switch executed
        "work_auto": 0.0 if (mode != "discrete" and external_interventions == 0) else float("nan"),
    }


def _exact_auroc(scores: np.ndarray, is_true: np.ndarray) -> float:
    if not (~is_true).any():
        return 1.0
    u = float(mannwhitneyu(scores[is_true], scores[~is_true], alternative="greater").statistic)
    return u / float(is_true.sum() * (~is_true).sum())


def run_living_platonic_arm(
    ZA_tr: np.ndarray,
    ZB_tr: np.ndarray,
    ZA_te: np.ndarray,
    ZB_te: np.ndarray,
    is_true_tr: np.ndarray,
    mode: str,
    r_clr: float,
    seed: int,
    eta_R: float = 2.5,
    eta_K: float = 0.8,
    T_end: float = 32.0,
    dt: float = 0.02,
) -> Dict[str, object]:
    """Run one matched cross-model alignment arm with label-free free-capital selection across
    both O(D) orientation components (det +1 and det -1 via axis-0 reflection on ZA) x 2 starts.

    Reports BOTH:
      - `lie_auc`: primary separation score (`K_fin` for `live`/`discrete`; `c_tr` for `frozen`/`procrustes_closed`)
      - `align_lie_auc`: continuous alignment `c_tr = <u_{A,i} R_fin, u_{B,i}>` AUROC across ALL four arms,
        enabling clean separation of score-resolution effects from genuine rotation-alignment gains.
    """
    M, D = ZA_tr.shape
    if mode == "procrustes_closed":
        R_mat, _ = orthogonal_procrustes(ZA_tr, ZB_tr)
        pred_te = ZA_te @ R_mat
        cos_vec = np.sum(pred_te * ZB_te, axis=1)
        cos_te = float(np.mean(cos_vec))
        sim = pred_te @ ZB_te.T
        order = np.argsort(-sim, axis=1)
        top1_vec = (order[:, 0] == np.arange(len(ZB_te))).astype(np.float64)
        top1 = float(np.mean(top1_vec))
        top5 = float(np.mean([i in order[i, :5] for i in range(len(ZB_te))]))
        c_tr = np.sum((ZA_tr @ R_mat) * ZB_tr, axis=1)
        auc_align = _exact_auroc(c_tr, is_true_tr)
        return {
            "held_cos": cos_te,
            "held_top1": top1,
            "held_top5": top5,
            "lie_auc": auc_align,
            "align_lie_auc": auc_align,
            "K_true_mean": 1.0,
            "K_lie_mean": 1.0 if (~is_true_tr).any() else 0.0,
            "K_ratio": 1.0,
            "F_end": float(np.mean(c_tr)),
            "cos_vec": cos_vec,
            "top1_vec": top1_vec,
            "score_tr": c_tr.copy(),
            "c_tr": c_tr.copy(),
        }

    rng = np.random.default_rng(seed)
    best_F = -1e18
    best_out: Dict[str, object] | None = None

    for flip in (1.0, -1.0):
        ZA_tr_f = ZA_tr.copy()
        ZA_te_f = ZA_te.copy()
        ZA_tr_f[:, 0] *= flip
        ZA_te_f[:, 0] *= flip

        for rep in range(2):
            if rep == 0:
                R_p, _ = orthogonal_procrustes(ZA_tr_f, ZB_tr)
                R0 = project_so_nearest(R_p)
            else:
                A = rng.normal(0.0, 0.5, size=(D, D))
                A = 0.5 * (A - A.T)
                R0 = cayley_so(A)

            K0 = np.full(M, 0.6, dtype=np.float64)
            trj = integrate_living_trajectory(
                ZA_tr_f, ZB_tr, R0, K0,
                mode=mode, r_clr=r_clr, eta_R=eta_R, eta_K=eta_K, T_end=T_end, dt=dt,
            )
            F_end = float(trj["F_end"])
            if F_end > best_F:
                best_F = F_end
                R_fin = trj["R"]
                K_fin = trj["K"]
                pred_te = ZA_te_f @ R_fin
                cos_vec = np.sum(pred_te * ZB_te, axis=1)
                cos_te = float(np.mean(cos_vec))
                sim = pred_te @ ZB_te.T
                order = np.argsort(-sim, axis=1)
                top1_vec = (order[:, 0] == np.arange(len(ZB_te))).astype(np.float64)
                top1 = float(np.mean(top1_vec))
                top5 = float(np.mean([i in order[i, :5] for i in range(len(ZB_te))]))

                c_tr = np.sum((ZA_tr_f @ R_fin) * ZB_tr, axis=1)
                score_vec = K_fin if mode != "frozen" else c_tr
                auc_score = _exact_auroc(score_vec, is_true_tr)
                auc_align = _exact_auroc(c_tr, is_true_tr)
                if (~is_true_tr).any():
                    k_true = float(np.mean(K_fin[is_true_tr]))
                    k_lie = float(np.mean(K_fin[~is_true_tr]))
                    k_ratio = k_true / max(k_lie, 1e-12)
                else:
                    k_true = float(np.mean(K_fin))
                    k_lie = 0.0
                    k_ratio = float("inf")

                best_out = {
                    "held_cos": cos_te,
                    "held_top1": top1,
                    "held_top5": top5,
                    "lie_auc": auc_score,
                    "align_lie_auc": auc_align,
                    "K_true_mean": k_true,
                    "K_lie_mean": k_lie,
                    "K_ratio": k_ratio,
                    "F_end": F_end,
                    "cos_vec": cos_vec,
                    "top1_vec": top1_vec,
                    "score_tr": score_vec.copy(),
                    "c_tr": c_tr.copy(),
                }

    if best_out is None:
        raise RuntimeError("No trajectory evaluated.")
    return best_out


def audit_living_ode_first_laws(
    ZA_tr: np.ndarray,
    ZB_tr: np.ndarray,
    r_clr: float,
    seed: int,
    T_end: float = 16.0,
    dt: float = 0.02,
) -> Dict[str, float]:
    """Deterministic Gate-1 first-law & RK2 step-halving convergence audit on real LLM spheres.

    Runs from an independent deterministic random start R0 in SO(D) on the exact real-LLM
    corrupted training pair up to T_end=16.0 (half of production T_end=32.0) at dt, dt/2, dt/4
    to verify second-order convergence (refine_ratio in [0.20, 0.30], ideal 0.25) and autonomous
    Lyapunov integral balance.
    """
    M, D = ZA_tr.shape
    rng = np.random.default_rng(seed)
    A = rng.normal(0.0, 0.4, size=(D, D))
    A = 0.5 * (A - A.T)
    R0 = cayley_so(A)
    K0 = np.full(M, 0.6, dtype=np.float64)

    t_c = integrate_living_trajectory(ZA_tr, ZB_tr, R0, K0, mode="live", r_clr=r_clr, T_end=T_end, dt=dt)
    t_m = integrate_living_trajectory(ZA_tr, ZB_tr, R0, K0, mode="live", r_clr=r_clr, T_end=T_end, dt=dt / 2.0)
    t_f = integrate_living_trajectory(ZA_tr, ZB_tr, R0, K0, mode="live", r_clr=r_clr, T_end=T_end, dt=dt / 4.0)

    e_cm = float(np.linalg.norm(t_c["R"] - t_m["R"]) + np.linalg.norm(t_c["K"] - t_m["K"]))
    e_mf = float(np.linalg.norm(t_m["R"] - t_f["R"]) + np.linalg.norm(t_m["K"] - t_f["K"]))
    refine_ratio = e_mf / max(e_cm, 1e-15)

    return {
        "work_auto": float(t_c["work_auto"]),
        "external_interventions": float(t_c["external_interventions"]),
        "balance_err": float(t_c["balance_err"]),
        "min_dF": float(t_c["min_dF"]),
        "min_K": float(t_c["min_K"]),
        "max_ortho_err": float(t_c["max_ortho_err"]),
        "max_det_err": float(t_c["max_det_err"]),
        "refine_e_cm": e_cm,
        "refine_e_mf": e_mf,
        "refine_ratio": refine_ratio,
        "F_start": float(t_c["F_start"]),
        "F_end": float(t_c["F_end"]),
    }

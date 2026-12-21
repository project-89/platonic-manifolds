"""Zero-clamp living CliffordCLR joint point + operator-transport + label-free operator-conjugation
physics on SO(D) x R_{>0}^M for Experiment R-J3 (Panel 2A).

Uses the exact Foundation Bessel ratio R_0(K) and exact CLR cost law Phi_r(K) from the
untouched locked bundle `prime_ladder_phase/physics.py`, and Cayley/SVD SO(D) maps from
`llm_prime_microscope/physics.py`.

Autonomous zero-work free-coherence-capital functional on (R in SO(D), K in R_{>0}^M):
    c_i(R) = (1 - w_op) <z_{A,i} R, z_{B,i}>
             + (w_op / G) sum_{g=1}^G <u_{A,i}^{(g)} R, u_{B,i}^{(g)}>
    F_conj(R) = lam_conj * sum_{g=1}^G tr(R^T A_g^T R B_g) / (||A_g||_F ||B_g||_F)
    F(R, K)   = (1 / M) sum_{i=1}^M [ K_i c_i(R) - Phi_r(K_i) ] + F_conj(R)

Exact variational equations of motion (zero clamps, matched K_init = 0.60 across all arms):
    dR / dt   = eta_R * R * xi_grad,   xi_grad = 0.5 * (R^T G_total - G_total^T R) in so(D)
    dK_i / dt = eta_K * (c_i(R) * R_0(K_i) - 2 * K_i / r)   [0 in matched frozen control]
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import mannwhitneyu

from experiments.geometry_of_number.llm_prime_microscope.physics import (
    cayley_so,
    project_so_nearest,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import (
    bessel_r0,
    clr_cost_exact,
    clr_cost_slope,
)

MATCHED_K_INIT: float = 0.60


def _exact_auroc(scores: np.ndarray, is_true: np.ndarray) -> float:
    if not (~is_true).any():
        return 1.0
    u = float(mannwhitneyu(scores[is_true], scores[~is_true], alternative="greater").statistic)
    return u / float(is_true.sum() * (~is_true).sum())


def eval_joint_F_and_rate(
    ZA: np.ndarray,
    ZB: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    ZA_ops: Sequence[np.ndarray],
    ZB_ops: Sequence[np.ndarray],
    ops_A: Sequence[np.ndarray],
    ops_B: Sequence[np.ndarray],
    op_norms: Sequence[float],
    w_op: float,
    lam_conj: float,
    r_clr: float,
    eta_R: float,
    eta_K: float,
    living_K: bool = True,
    compute_F: bool = True,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact joint free capital F, Lyapunov rate dF/dt, skew-gradient xi,
    CLR drift dK, and joint link alignments c.

    Setting `compute_F=False` skips `clr_cost_exact` and `clr_cost_slope` while returning
    bit-exact identical `(xi, dK, c)` for RK2 intermediate substeps.
    """
    M = ZA.shape[0]
    m_ops = len(ZA_ops)
    w_pt = 1.0 - w_op if m_ops > 0 else 1.0
    w_each = (w_op / float(m_ops)) if (m_ops > 0 and w_op > 0.0) else 0.0

    c = w_pt * np.sum((ZA @ R) * ZB, axis=1)
    G = w_pt * (ZA.T @ (K[:, None] * ZB))
    if w_each > 0.0:
        for za_o, zb_o in zip(ZA_ops, ZB_ops):
            c = c + w_each * np.sum((za_o @ R) * zb_o, axis=1)
            G = G + w_each * (za_o.T @ (K[:, None] * zb_o))
    G = G / float(M)

    f_conj = 0.0
    if lam_conj > 0.0 and len(ops_A) > 0:
        for A, B, nm in zip(ops_A, ops_B, op_norms):
            inv_nm = lam_conj / nm
            if compute_F:
                f_conj += inv_nm * float(np.sum((R.T @ A @ R) * B))
            G = G + inv_nm * (A @ R @ B.T + A.T @ R @ B)

    Am = R.T @ G
    xi = 0.5 * (Am - Am.T)

    if living_K:
        r0 = bessel_r0(K)
        dK = eta_K * (c * r0 - 2.0 * K / r_clr)
    else:
        dK = np.zeros_like(K)

    if not compute_F:
        return 0.0, 0.0, xi, dK, c

    phi = clr_cost_exact(K, r_clr)
    F_val = float(np.mean(K * c - phi)) + f_conj
    rot_rate = eta_R * float(np.sum(xi * xi))
    if living_K:
        slope = clr_cost_slope(K, r_clr)
        k_rate = float(np.mean((c - slope) * dK))
    else:
        k_rate = 0.0
    return F_val, rot_rate + k_rate, xi, dK, c


def integrate_joint_trajectory(
    ZA: np.ndarray,
    ZB: np.ndarray,
    R_init: np.ndarray,
    K_init: np.ndarray,
    ZA_ops: Sequence[np.ndarray],
    ZB_ops: Sequence[np.ndarray],
    ops_A: Sequence[np.ndarray],
    ops_B: Sequence[np.ndarray],
    w_op: float,
    lam_conj: float,
    living_K: bool,
    r_clr: float,
    eta_R: float = 2.5,
    eta_K: float = 0.8,
    T_end: float = 32.0,
    dt: float = 0.02,
    record_lyapunov: bool = False,
) -> Dict[str, object]:
    """Integrate (R(t), K(t)) under RK2 midpoint with exact Cayley SO(D) retraction.

    Zero clamps, zero external interventions. Reuses end-of-step (xi, dK) as next-step
    stage-1 derivatives so trajectories are bit-exact identical whether `record_lyapunov`
    is True or False. When `record_lyapunov=True`, records exact per-step `min_dF`,
    trapezoidal integral balance, and composite Simpson integral balance (even `n_steps`).
    """
    R = R_init.copy()
    K = K_init.copy()
    n_steps = int(round(T_end / dt))
    if abs(n_steps * dt - T_end) > 1e-9:
        raise ValueError(f"T_end={T_end} must be an exact multiple of dt={dt}")
    if record_lyapunov and (n_steps % 2 != 0):
        raise ValueError(f"Simpson balance requires even n_steps, got {n_steps}")

    op_norms = [max(float(np.linalg.norm(A) * np.linalg.norm(B)), 1e-12) for A, B in zip(ops_A, ops_B)]

    F_prev, rate_prev, xi1, dK1, c_cur = eval_joint_F_and_rate(
        ZA, ZB, R, K, ZA_ops, ZB_ops, ops_A, ops_B, op_norms,
        w_op=w_op, lam_conj=lam_conj, r_clr=r_clr, eta_R=eta_R, eta_K=eta_K,
        living_K=living_K, compute_F=True,
    )
    F_start = F_prev
    rates: List[float] = [rate_prev] if record_lyapunov else []
    min_dF = float("inf")
    min_K = float(np.min(K))
    max_ortho_err = 0.0
    max_det_err = 0.0

    for step in range(n_steps):
        R_mid = R @ cayley_so(0.5 * dt * eta_R * xi1)
        K_mid = K + 0.5 * dt * dK1
        if float(np.min(K_mid)) <= 0.0:
            raise RuntimeError(f"Non-positive midpoint spring K_mid={float(np.min(K_mid))}")

        _, _, xi2, dK2, _ = eval_joint_F_and_rate(
            ZA, ZB, R_mid, K_mid, ZA_ops, ZB_ops, ops_A, ops_B, op_norms,
            w_op=w_op, lam_conj=lam_conj, r_clr=r_clr, eta_R=eta_R, eta_K=eta_K,
            living_K=living_K, compute_F=False,
        )
        R = R @ cayley_so(dt * eta_R * xi2)
        K = K + dt * dK2
        k_lo = float(np.min(K))
        if k_lo <= 0.0:
            raise RuntimeError(f"Non-positive spring K={k_lo}")
        if k_lo < min_K:
            min_K = k_lo

        need_F = record_lyapunov or (step == n_steps - 1)
        F_now, rate_now, xi1, dK1, c_cur = eval_joint_F_and_rate(
            ZA, ZB, R, K, ZA_ops, ZB_ops, ops_A, ops_B, op_norms,
            w_op=w_op, lam_conj=lam_conj, r_clr=r_clr, eta_R=eta_R, eta_K=eta_K,
            living_K=living_K, compute_F=need_F,
        )
        if record_lyapunov:
            dF = F_now - F_prev
            if dF < min_dF:
                min_dF = dF
            rates.append(rate_now)
            F_prev = F_now
        elif step == n_steps - 1:
            F_prev = F_now

        if step % 200 == 0 or step == n_steps - 1:
            o_err = float(np.max(np.abs(R.T @ R - np.eye(R.shape[0]))))
            d_err = abs(float(np.linalg.det(R)) - 1.0)
            if o_err > max_ortho_err:
                max_ortho_err = o_err
            if d_err > max_det_err:
                max_det_err = d_err

    if record_lyapunov:
        r_arr = np.asarray(rates, dtype=np.float64)
        trap_int = float(dt * (0.5 * r_arr[0] + np.sum(r_arr[1:-1]) + 0.5 * r_arr[-1]))
        simp_int = float(
            (dt / 3.0) * (r_arr[0] + r_arr[-1] + 4.0 * np.sum(r_arr[1:-1:2]) + 2.0 * np.sum(r_arr[2:-2:2]))
        )
        trap_balance_err = abs((F_prev - F_start) - trap_int)
        simpson_balance_err = abs((F_prev - F_start) - simp_int)
    else:
        trap_int = 0.0
        simp_int = 0.0
        trap_balance_err = 0.0
        simpson_balance_err = 0.0
        min_dF = 0.0

    return {
        "R": R,
        "K": K,
        "c": c_cur,
        "F_start": F_start,
        "F_end": F_prev,
        "trap_integral_rate": trap_int,
        "simpson_integral_rate": simp_int,
        "trap_balance_err": trap_balance_err,
        "simpson_balance_err": simpson_balance_err,
        "min_dF": min_dF,
        "min_K": min_K,
        "max_ortho_err": max_ortho_err,
        "max_det_err": max_det_err,
        "external_interventions": 0,
        "work_auto": 0.0,
    }


def run_joint_bridge_arm(
    ZA_tr: np.ndarray,
    ZB_tr: np.ndarray,
    ZA_te: np.ndarray,
    ZB_te: np.ndarray,
    is_true_tr: np.ndarray,
    ZA_ops: Sequence[np.ndarray],
    ZB_ops: Sequence[np.ndarray],
    ops_A: Sequence[np.ndarray],
    ops_B: Sequence[np.ndarray],
    arm: str,
    r_clr: float,
    seed: int,
    w_op_bridge: float = 0.25,
    lam_conj_bridge: float = 0.25,
    K_init: float = MATCHED_K_INIT,
    eta_R: float = 2.5,
    eta_K: float = 0.8,
    T_end: float = 32.0,
    dt: float = 0.02,
) -> Dict[str, object]:
    """Run one matched cross-model alignment arm from the 5-arm factorial design:
      - `procrustes_point`: static O(D) point Procrustes baseline
      - `frozen_op_bridge`: matched K_init=0.60, dK/dt=0, w_op=w_op_bridge, lam_conj=0.0
      - `live_point`:       matched K_init=0.60, dK/dt!=0, w_op=0.0, lam_conj=0.0 (R-J2 point dynamics with Kabsch SO(D) start)
      - `live_conj_only`:   matched K_init=0.60, dK/dt!=0, w_op=0.0, lam_conj=lam_conj_bridge
      - `live_op_bridge`:   matched K_init=0.60, dK/dt!=0, w_op=w_op_bridge, lam_conj=0.0
    """
    M, D = ZA_tr.shape
    thr_4_over_r = 4.0 / r_clr

    if arm == "procrustes_point":
        R_mat, _ = orthogonal_procrustes(ZA_tr, ZB_tr)
        pred_te = ZA_te @ R_mat
        cos_vec = np.sum(pred_te * ZB_te, axis=1)
        sim = pred_te @ ZB_te.T
        order = np.argsort(-sim, axis=1)
        top1_vec = (order[:, 0] == np.arange(len(ZB_te))).astype(np.float64)
        top5 = float(np.mean([i in order[i, :5] for i in range(len(ZB_te))]))
        c_pt = np.sum((ZA_tr @ R_mat) * ZB_tr, axis=1)
        auc_align = _exact_auroc(c_pt, is_true_tr)
        return {
            "held_cos": float(np.mean(cos_vec)),
            "held_top1": float(np.mean(top1_vec)),
            "held_top5": top5,
            "lie_auc": auc_align,
            "align_lie_auc": auc_align,
            "rival_gt_4_over_r": float(np.mean(c_pt[~is_true_tr] > thr_4_over_r)) if (~is_true_tr).any() else 0.0,
            "true_gt_4_over_r": float(np.mean(c_pt[is_true_tr] > thr_4_over_r)),
            "K_true_mean": float(K_init),
            "K_lie_mean": float(K_init) if (~is_true_tr).any() else 0.0,
            "K_ratio": 1.0,
            "F_end": float(np.mean(c_pt)),
            "cos_vec": cos_vec,
            "top1_vec": top1_vec,
            "score_tr": c_pt.copy(),
            "c_tr": c_pt.copy(),
        }

    cfg = {
        "frozen_op_bridge": (False, w_op_bridge, 0.0),
        "live_point": (True, 0.0, 0.0),
        "live_conj_only": (True, 0.0, lam_conj_bridge),
        "live_op_bridge": (True, w_op_bridge, 0.0),
    }
    if arm not in cfg:
        raise ValueError(f"Unknown arm: {arm}")
    living_K, w_op, lam_conj = cfg[arm]

    rng = np.random.default_rng(seed)
    best_F = -1e18
    best_out: Dict[str, object] | None = None

    m_ops = len(ZA_ops)
    w_pt = 1.0 - w_op if m_ops > 0 else 1.0
    w_each = (w_op / float(m_ops)) if (m_ops > 0 and w_op > 0.0) else 0.0

    for flip in (1.0, -1.0):
        F_mat = np.eye(D, dtype=np.float64)
        F_mat[0, 0] = flip
        ZA_tr_f = ZA_tr @ F_mat
        ZA_te_f = ZA_te @ F_mat
        ZA_ops_f = [z @ F_mat for z in ZA_ops]
        ops_A_f = [F_mat @ A @ F_mat for A in ops_A]

        for rep in range(2):
            if rep == 0:
                G0 = w_pt * (ZA_tr_f.T @ ZB_tr)
                if w_each > 0.0:
                    for za_o, zb_o in zip(ZA_ops_f, ZB_ops):
                        G0 = G0 + w_each * (za_o.T @ zb_o)
                R0 = project_so_nearest(G0)
            else:
                A0 = rng.normal(0.0, 0.5, size=(D, D))
                A0 = 0.5 * (A0 - A0.T)
                R0 = cayley_so(A0)

            K0 = np.full(M, K_init, dtype=np.float64)
            trj = integrate_joint_trajectory(
                ZA_tr_f, ZB_tr, R0, K0,
                ZA_ops=ZA_ops_f, ZB_ops=ZB_ops, ops_A=ops_A_f, ops_B=ops_B,
                w_op=w_op, lam_conj=lam_conj, living_K=living_K,
                r_clr=r_clr, eta_R=eta_R, eta_K=eta_K, T_end=T_end, dt=dt,
                record_lyapunov=False,
            )
            F_end = float(trj["F_end"])
            if F_end > best_F:
                best_F = F_end
                R_fin = trj["R"]
                K_fin = trj["K"]
                c_tr = trj["c"]
                pred_te = ZA_te_f @ R_fin
                cos_vec = np.sum(pred_te * ZB_te, axis=1)
                sim = pred_te @ ZB_te.T
                order = np.argsort(-sim, axis=1)
                top1_vec = (order[:, 0] == np.arange(len(ZB_te))).astype(np.float64)
                top5 = float(np.mean([i in order[i, :5] for i in range(len(ZB_te))]))

                score_vec = K_fin if living_K else c_tr
                auc_score = _exact_auroc(score_vec, is_true_tr)
                auc_align = _exact_auroc(c_tr, is_true_tr)
                if (~is_true_tr).any():
                    k_true = float(np.mean(K_fin[is_true_tr]))
                    k_lie = float(np.mean(K_fin[~is_true_tr]))
                    k_ratio = k_true / max(k_lie, 1e-12)
                    riv_gt = float(np.mean(c_tr[~is_true_tr] > thr_4_over_r))
                else:
                    k_true = float(np.mean(K_fin))
                    k_lie = 0.0
                    k_ratio = float("inf")
                    riv_gt = 0.0
                true_gt = float(np.mean(c_tr[is_true_tr] > thr_4_over_r))

                best_out = {
                    "held_cos": float(np.mean(cos_vec)),
                    "held_top1": float(np.mean(top1_vec)),
                    "held_top5": top5,
                    "lie_auc": auc_score,
                    "align_lie_auc": auc_align,
                    "rival_gt_4_over_r": riv_gt,
                    "true_gt_4_over_r": true_gt,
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


def audit_joint_first_laws_and_equivariance(
    ZA_tr: np.ndarray,
    ZB_tr: np.ndarray,
    ZA_ops: Sequence[np.ndarray],
    ZB_ops: Sequence[np.ndarray],
    ops_A: Sequence[np.ndarray],
    ops_B: Sequence[np.ndarray],
    w_op: float,
    lam_conj: float,
    r_clr: float,
    seed: int,
    K_init: float = MATCHED_K_INIT,
    T_end: float = 16.0,
    dt: float = 0.02,
) -> Dict[str, object]:
    """Gate-1 first-law RK2 step-halving convergence, Simpson Lyapunov balance on BOTH
    `live` and `frozen` (matched K_init), and exact two-path O(D) equivariance audit
    (det = +1 AND det = -1) directly on real frozen LLM spheres + operators.
    """
    M, D = ZA_tr.shape
    rng = np.random.default_rng(seed)
    A0 = rng.normal(0.0, 0.4, size=(D, D))
    A0 = 0.5 * (A0 - A0.T)
    R0 = cayley_so(A0)
    K0 = np.full(M, K_init, dtype=np.float64)

    arms_audit: Dict[str, Dict[str, float]] = {}
    for arm_name, living_K in (("live", True), ("frozen", False)):
        t_c = integrate_joint_trajectory(
            ZA_tr, ZB_tr, R0, K0, ZA_ops, ZB_ops, ops_A, ops_B,
            w_op=w_op, lam_conj=lam_conj, living_K=living_K, r_clr=r_clr,
            T_end=T_end, dt=dt, record_lyapunov=True,
        )
        t_m = integrate_joint_trajectory(
            ZA_tr, ZB_tr, R0, K0, ZA_ops, ZB_ops, ops_A, ops_B,
            w_op=w_op, lam_conj=lam_conj, living_K=living_K, r_clr=r_clr,
            T_end=T_end, dt=dt / 2.0, record_lyapunov=False,
        )
        t_f = integrate_joint_trajectory(
            ZA_tr, ZB_tr, R0, K0, ZA_ops, ZB_ops, ops_A, ops_B,
            w_op=w_op, lam_conj=lam_conj, living_K=living_K, r_clr=r_clr,
            T_end=T_end, dt=dt / 4.0, record_lyapunov=False,
        )
        e_cm = float(np.linalg.norm(t_c["R"] - t_m["R"]) + np.linalg.norm(t_c["K"] - t_m["K"]))
        e_mf = float(np.linalg.norm(t_m["R"] - t_f["R"]) + np.linalg.norm(t_m["K"] - t_f["K"]))
        arms_audit[arm_name] = {
            "work_auto": float(t_c["work_auto"]),
            "external_interventions": float(t_c["external_interventions"]),
            "trap_balance_err": float(t_c["trap_balance_err"]),
            "simpson_balance_err": float(t_c["simpson_balance_err"]),
            "min_dF": float(t_c["min_dF"]),
            "min_K": float(t_c["min_K"]),
            "max_ortho_err": float(t_c["max_ortho_err"]),
            "max_det_err": float(t_c["max_det_err"]),
            "refine_e_cm": e_cm,
            "refine_e_mf": e_mf,
            "refine_ratio": float(e_mf / max(e_cm, 1e-15)),
            "F_start": float(t_c["F_start"]),
            "F_end": float(t_c["F_end"]),
        }

    # Exact two-path O(D) equivariance on live trajectory (T_eq = 8.0) for det = +1 and det = -1
    T_eq = 8.0
    base_trj = integrate_joint_trajectory(
        ZA_tr, ZB_tr, R0, K0, ZA_ops, ZB_ops, ops_A, ops_B,
        w_op=w_op, lam_conj=lam_conj, living_K=True, r_clr=r_clr,
        T_end=T_eq, dt=dt, record_lyapunov=False,
    )
    equiv_audit: Dict[str, Dict[str, float]] = {}
    for det_tag, det_sign in (("det_plus1", 1.0), ("det_minus1", -1.0)):
        UA, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(D, D)))
        UB, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(D, D)))
        if np.linalg.det(UA) * det_sign < 0.0:
            UA[:, 0] *= -1.0
        if np.linalg.det(UB) * det_sign < 0.0:
            UB[:, 0] *= -1.0
        trj_rot = integrate_joint_trajectory(
            ZA_tr @ UA,
            ZB_tr @ UB,
            UA.T @ R0 @ UB,
            K0,
            [z @ UA for z in ZA_ops],
            [z @ UB for z in ZB_ops],
            [UA.T @ A @ UA for A in ops_A],
            [UB.T @ B @ UB for B in ops_B],
            w_op=w_op,
            lam_conj=lam_conj,
            living_K=True,
            r_clr=r_clr,
            T_end=T_eq,
            dt=dt,
            record_lyapunov=False,
        )
        equiv_audit[det_tag] = {
            "det_UA": float(np.linalg.det(UA)),
            "det_UB": float(np.linalg.det(UB)),
            "max_R_err": float(np.max(np.abs(trj_rot["R"] - UA.T @ base_trj["R"] @ UB))),
            "max_K_err": float(np.max(np.abs(trj_rot["K"] - base_trj["K"]))),
            "F_end_err": float(abs(float(trj_rot["F_end"]) - float(base_trj["F_end"]))),
        }

    return {
        "live": arms_audit["live"],
        "frozen": arms_audit["frozen"],
        "two_path_equivariance": equiv_audit,
    }

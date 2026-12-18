"""Fair, compute-matched and annealing-matched non-living & classical baselines for R-X12."""
import math
from typing import Dict, Tuple
import numpy as np
from .physics import (
    CompactAnnealParams,
    ConformalAnnealParams,
    _cosine_cool,
    cayley_batch,
    init_conformal_state,
    random_so_batch,
    run_compact_so,
)


def run_compact_m_estimator_flow(
    N: int,
    M_op: int,
    D: int,
    edges: np.ndarray,
    params: CompactAnnealParams,
    loss: str = "huber",
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Matched static SO(D) + annealed InfoNCE flow with Huber or Tukey robust edge loss (dK/dt = 0)."""
    rng = np.random.default_rng(seed)
    R_b = params.R_batch
    Q = rng.normal(0.0, 1.0, size=(R_b, N, D))
    Q /= np.linalg.norm(Q, axis=2, keepdims=True)
    R = random_so_batch(rng, R_b, M_op, D, abelian=False)

    src = edges[:, 0].astype(np.int64)
    dst = edges[:, 1].astype(np.int64)
    op = edges[:, 2].astype(np.int64)
    op_masks = [op == a for a in range(M_op)]
    E = len(edges)
    M_dst_T = np.zeros((N, E), dtype=np.float64)
    M_dst_T[dst, np.arange(E)] = 1.0
    M_src_T = np.zeros((N, E), dtype=np.float64)
    M_src_T[src, np.arange(E)] = 1.0

    k_scale = 1.6
    delta_h = 0.50
    c_tukey = 1.00

    def edge_loss_and_weight(c_e: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        d2 = np.maximum(2.0 - 2.0 * c_e, 0.0)
        d = np.sqrt(d2 + 1e-18)
        if loss == "huber":
            rho = np.where(d <= delta_h, 0.5 * d2, delta_h * (d - 0.5 * delta_h))
            w = np.where(d <= delta_h, 1.0, delta_h / d)
        elif loss == "tukey":
            u = d / c_tukey
            rho = np.where(d < c_tukey, (c_tukey ** 2 / 6.0) * (1.0 - (1.0 - u * u) ** 3), c_tukey ** 2 / 6.0)
            w = np.where(d < c_tukey, (1.0 - u * u) ** 2, 0.0)
        else:
            raise ValueError(f"Unknown robust loss: {loss}")
        return rho, k_scale * w

    def transport(Q_, R_):
        RQ_s = np.empty((R_b, E, D), dtype=np.float64)
        RtQ_d = np.empty((R_b, E, D), dtype=np.float64)
        for a, m in enumerate(op_masks):
            if not np.any(m):
                continue
            Ra = R_[:, a, :, :]
            RQ_s[:, m, :] = np.matmul(Q_[:, src[m], :], np.swapaxes(Ra, 1, 2))
            RtQ_d[:, m, :] = np.matmul(Q_[:, dst[m], :], Ra)
        c_e = np.sum(Q_[:, dst, :] * RQ_s, axis=2)
        return RQ_s, RtQ_d, c_e

    def gd_at(t_phys: float) -> float:
        if not params.anneal:
            return params.gd_cold
        w, _ = _cosine_cool(t_phys, params.T_cool)
        return params.gd_cold + (params.gd_hot - params.gd_cold) * w

    def derivs(Q_, R_, gd_t: float):
        RQ_s, RtQ_d, c_e = transport(Q_, R_)
        _, w_eff = edge_loss_and_weight(c_e)
        gQ = np.matmul(M_dst_T, w_eff[:, :, None] * RQ_s) + \
             np.matmul(M_src_T, w_eff[:, :, None] * RtQ_d)
        gQ -= params.g1 * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (params.g2 / N) * np.matmul(G, Q_)
        logits = params.beta * G
        logits -= np.max(logits, axis=2, keepdims=True)
        ex = np.exp(logits)
        P = ex / np.sum(ex, axis=2, keepdims=True)
        gQ -= gd_t * np.matmul(P + np.swapaxes(P, 1, 2), Q_)
        vQ = gQ - np.sum(Q_ * gQ, axis=2, keepdims=True) * Q_
        Omega = np.zeros_like(R_)
        for a, m in enumerate(op_masks):
            if not np.any(m):
                continue
            Qd_w = w_eff[:, m, None] * Q_[:, dst[m], :]
            M_a = np.matmul(np.swapaxes(Qd_w, 1, 2), Q_[:, src[m], :])
            MRt = np.matmul(M_a, np.swapaxes(R_[:, a, :, :], 1, 2))
            Omega[:, a, :, :] = 0.5 * (MRt - np.swapaxes(MRt, 1, 2))
        return vQ, params.eta_r * Omega

    dt = params.dt
    for step in range(params.steps):
        gd1 = gd_at(step * dt)
        gd2 = gd_at((step + 0.5) * dt)
        vQ1, O1 = derivs(Q, R, gd1)
        Qm = Q + 0.5 * dt * vQ1
        Qm /= np.linalg.norm(Qm, axis=2, keepdims=True)
        Rm = cayley_batch(0.5 * dt * O1, R)
        vQ2, O2 = derivs(Qm, Rm, gd2)
        Q = Q + dt * vQ2
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = cayley_batch(dt * O2, R)

    _, _, c_fin = transport(Q, R)
    rho, w_fin = edge_loss_and_weight(c_fin)
    G = np.matmul(Q, np.swapaxes(Q, 1, 2))
    mx = np.max(params.beta * G, axis=2, keepdims=True)
    lse = mx[:, :, 0] + np.log(np.mean(np.exp(params.beta * G - mx), axis=2))
    obj = (
        -k_scale * np.sum(rho, axis=1)
        - 0.5 * params.g1 * np.sum(np.sum(Q, axis=1) ** 2, axis=1)
        - 0.25 * (params.g2 / N) * np.sum(G * G, axis=(1, 2))
        - (params.gd_cold / params.beta) * np.sum(lse, axis=1)
    )
    best = int(np.argmax(obj))
    return {"Q": Q[best], "R": R[best], "K": w_fin[best], "F": float(obj[best])}


def run_huber_irls_procrustes(
    N: int,
    M_op: int,
    D: int,
    edges: np.ndarray,
    R_batch: int = 8,
    iters: int = 40,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Classical non-ODE alternating Huber-IRLS + orthogonal Procrustes SVD solver."""
    rng = np.random.default_rng(seed)
    src = edges[:, 0].astype(np.int64)
    dst = edges[:, 1].astype(np.int64)
    op = edges[:, 2].astype(np.int64)
    op_masks = [op == a for a in range(M_op)]
    delta = 0.50

    best_obj = -float("inf")
    best_Q = best_R = best_w = None

    for _ in range(R_batch):
        Q = rng.normal(0.0, 1.0, size=(N, D))
        Q -= Q.mean(axis=0, keepdims=True)
        U, _, Vt = np.linalg.svd(Q, full_matrices=False)
        Q = U @ Vt
        Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
        R = random_so_batch(rng, 1, M_op, D)[0]
        w = np.ones(len(edges), dtype=np.float64)

        for _it in range(iters):
            for a, m in enumerate(op_masks):
                if not np.any(m):
                    continue
                M_a = (w[m, None] * Q[dst[m]]).T @ Q[src[m]]
                U_p, _, Vt_p = np.linalg.svd(M_a)
                Ra = U_p @ Vt_p
                if np.linalg.det(Ra) < 0.0:
                    U_p[:, -1] *= -1.0
                    Ra = U_p @ Vt_p
                R[a] = Ra
            acc = np.zeros_like(Q)
            deg = np.zeros(N, dtype=np.float64)
            for a, m in enumerate(op_masks):
                if not np.any(m):
                    continue
                wm = w[m]
                RQ_s = Q[src[m]] @ R[a].T
                RtQ_d = Q[dst[m]] @ R[a]
                np.add.at(acc, dst[m], wm[:, None] * RQ_s)
                np.add.at(acc, src[m], wm[:, None] * RtQ_d)
                np.add.at(deg, dst[m], wm)
                np.add.at(deg, src[m], wm)
            Q_new = 0.35 * Q + 0.65 * (acc / np.maximum(deg[:, None], 1e-6))
            Q_new -= Q_new.mean(axis=0, keepdims=True)
            U_q, _, Vt_q = np.linalg.svd(Q_new, full_matrices=False)
            Q = U_q @ Vt_q
            Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
            d = np.empty(len(edges), dtype=np.float64)
            for a, m in enumerate(op_masks):
                if not np.any(m):
                    continue
                diff = Q[dst[m]] - Q[src[m]] @ R[a].T
                d[m] = np.linalg.norm(diff, axis=1)
            w = np.where(d <= delta, 1.0, delta / np.maximum(d, 1e-12))

        rho = np.where(d <= delta, 0.5 * d * d, delta * (d - 0.5 * delta))
        obj = -float(np.sum(rho))
        if obj > best_obj:
            best_obj = obj
            best_Q = Q.copy()
            best_R = R.copy()
            best_w = w.copy()

    return {"Q": best_Q, "R": best_R, "K": best_w, "F": best_obj}


def run_transition_table(
    N: int,
    M_op: int,
    obs_edges: np.ndarray,
    held_edges: np.ndarray,
    comp_edges: np.ndarray,
) -> Dict[str, float]:
    counts = np.zeros((N, M_op, N), dtype=np.int64)
    for s, d, o in obs_edges:
        counts[int(s), int(o), int(d)] += 1
    pred = np.full((N, M_op), -1, dtype=np.int64)
    for s in range(N):
        for o in range(M_op):
            if np.any(counts[s, o] > 0):
                pred[s, o] = int(np.argmax(counts[s, o]))
    held_ok = sum(1 for s, d, o in held_edges if pred[int(s), int(o)] == int(d))
    comp_ok = 0
    for s, d in comp_edges:
        mid = pred[int(s), 2]
        if mid >= 0 and pred[int(mid), 1] == int(d):
            comp_ok += 1
    return {
        "held_acc": held_ok / max(1, len(held_edges)),
        "comp_acc": comp_ok / max(1, len(comp_edges)),
    }


def run_compact_so8_open(W: int, M_op: int, edges: np.ndarray, seed: int = 0) -> Dict[str, np.ndarray]:
    """Gap 1 ablation: full living basin-annealed SO(8) + CLR + InfoNCE on open {1..W} (matched 7000 steps)."""
    params = CompactAnnealParams(steps=7000, R_batch=8, T_cool=98.0)
    res = run_compact_so(W, M_op, 8, edges, params=params, mode="live_anneal", seed=seed)
    res["lam"] = np.log(np.abs(np.linalg.det(res["R"])))
    return res


def run_conformal_m_estimator_flow(
    W: int,
    M_op: int,
    edges: np.ndarray,
    params: ConformalAnnealParams,
    loss: str = "huber",
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Matched static 2D conformal SL(2, R) + 2D InfoNCE flow with Huber or Tukey edge loss (dK/dt = 0)."""
    rng = np.random.default_rng(seed)
    R_b = params.R_batch
    x, y, lam, bt = init_conformal_state(rng, R_b, W, M_op)

    E = len(edges)
    src = edges[:, 0].astype(np.int64)
    dst = edges[:, 1].astype(np.int64)
    op = edges[:, 2].astype(np.int64)
    M_dst = np.zeros((E, W), dtype=np.float64)
    M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64)
    M_src[np.arange(E), src] = 1.0
    M_opm = np.zeros((E, M_op), dtype=np.float64)
    M_opm[np.arange(E), op] = 1.0

    s2_cold = params.sigma_cold * params.sigma_cold
    gd = params.tau * params.beta
    base_scale = 1.6 * (4.0 / s2_cold)
    delta_h_cold = 0.28
    c_tukey_cold = 0.65

    def sig_at(t_phys: float) -> float:
        if not params.anneal:
            return params.sigma_cold
        w, _ = _cosine_cool(t_phys, params.T_cool)
        return params.sigma_cold + (params.sigma_hot - params.sigma_cold) * w

    def edge_rho_fac(dx: np.ndarray, dy: np.ndarray, sig_t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d2 = dx * dx + dy * dy
        d = np.sqrt(d2 + 1e-18)
        ratio = sig_t / params.sigma_cold
        scale = 1.6 * (4.0 / (sig_t * sig_t))
        if loss == "huber":
            dh = delta_h_cold * ratio
            rho = np.where(d <= dh, 0.5 * d2, dh * (d - 0.5 * dh))
            w = np.where(d <= dh, 1.0, dh / d)
        elif loss == "tukey":
            ct = c_tukey_cold * ratio
            u = d / ct
            rho = np.where(d < ct, (ct ** 2 / 6.0) * (1.0 - (1.0 - u * u) ** 3), ct ** 2 / 6.0)
            w = np.where(d < ct, (1.0 - u * u) ** 2, 0.0)
        else:
            raise ValueError(f"Unknown robust loss: {loss}")
        return scale * rho, -scale * w, w

    def derivs(x_, y_, lam_, bt_, sig_t: float):
        lam_abs = float(np.max(np.abs(lam_)))
        if not (lam_abs <= 20.0 and math.isfinite(lam_abs)):
            raise RuntimeError(f"M-estimator conformal scale overflow: max|lam|={lam_abs}")
        ep_e = np.exp(0.5 * lam_)[:, op]
        em_e = np.exp(-0.5 * lam_)[:, op]
        dx = em_e * x_[:, dst] - ep_e * x_[:, src] - bt_[:, op]
        dy = em_e * y_[:, dst] - ep_e * y_[:, src]
        _, fac, _ = edge_rho_fac(dx, dy, sig_t)
        k_fx = fac * dx
        k_fy = fac * dy
        gx = (k_fx * em_e) @ M_dst - (k_fx * ep_e) @ M_src
        gy_v = (k_fy * em_e) @ M_dst - (k_fy * ep_e) @ M_src
        gx -= params.g1 * np.sum(x_, axis=1, keepdims=True)
        gx -= (params.gv / W) * (np.mean(x_ * x_, axis=1, keepdims=True) - 1.0) * x_
        gy_v -= params.gy * y_
        diffx = x_[:, :, None] - x_[:, None, :]
        diffy = y_[:, :, None] - y_[:, None, :]
        dist2 = diffx * diffx + diffy * diffy
        logits = -params.beta * dist2
        logits -= np.max(logits, axis=2, keepdims=True)
        ex = np.exp(logits)
        P = ex / np.sum(ex, axis=2, keepdims=True)
        P_sym = P + np.swapaxes(P, 1, 2)
        gx += 2.0 * gd * np.sum(P_sym * diffx, axis=2)
        gy_v += 2.0 * gd * np.sum(P_sym * diffy, axis=2)
        gl = (-0.5 * (
            k_fx * (em_e * x_[:, dst] + ep_e * x_[:, src])
            + k_fy * (em_e * y_[:, dst] + ep_e * y_[:, src])
        )) @ M_opm
        gb = (-k_fx) @ M_opm
        return params.eta_u * gx, params.eta_u * gy_v, params.eta_l * gl, params.eta_b * gb

    dt = params.dt
    for step in range(params.steps):
        s1 = sig_at(step * dt)
        s2_t = sig_at((step + 0.5) * dt)
        gx1, gy1, gl1, gb1 = derivs(x, y, lam, bt, s1)
        xm = x + 0.5 * dt * gx1
        ym = y + 0.5 * dt * gy1
        lm = lam + 0.5 * dt * gl1
        bm = bt + 0.5 * dt * gb1
        gx2, gy2, gl2, gb2 = derivs(xm, ym, lm, bm, s2_t)
        x = x + dt * gx2
        y = y + dt * gy2
        lam = lam + dt * gl2
        bt = bt + dt * gb2

    lam_fin_abs = float(np.max(np.abs(lam)))
    if not (lam_fin_abs <= 20.0 and math.isfinite(lam_fin_abs)):
        raise RuntimeError(f"M-estimator terminal conformal scale overflow: max|lam|={lam_fin_abs}")
    ep_e = np.exp(0.5 * lam)[:, op]
    em_e = np.exp(-0.5 * lam)[:, op]
    dx = em_e * x[:, dst] - ep_e * x[:, src] - bt[:, op]
    dy = em_e * y[:, dst] - ep_e * y[:, src]
    rho_tot, _, w_fin = edge_rho_fac(dx, dy, params.sigma_cold)
    diffx = x[:, :, None] - x[:, None, :]
    diffy = y[:, :, None] - y[:, None, :]
    dist2 = diffx * diffx + diffy * diffy
    mx = np.max(-params.beta * dist2, axis=2, keepdims=True)
    lse = mx[:, :, 0] + np.log(np.mean(np.exp(-params.beta * dist2 - mx), axis=2))
    obj = (
        -np.sum(rho_tot, axis=1)
        - 0.5 * params.g1 * (np.sum(x, axis=1) ** 2)
        - 0.25 * params.gv * ((np.mean(x * x, axis=1) - 1.0) ** 2)
        - 0.5 * params.gy * np.sum(y * y, axis=1)
        - params.tau * np.sum(lse, axis=1)
    )
    best = int(np.argmax(obj))
    b_phys = np.exp(0.5 * lam[best]) * bt[best]
    return {"x": x[best], "y": y[best], "lam": lam[best], "b": b_phys, "K": w_fin[best], "F": float(obj[best])}


def run_irls_aff(
    W: int,
    M_op: int,
    edges: np.ndarray,
    R_batch: int = 8,
    iters: int = 50,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Classical non-ODE alternating Huber-IRLS 1D affine least-squares solver."""
    rng = np.random.default_rng(seed)
    src = edges[:, 0].astype(np.int64)
    dst = edges[:, 1].astype(np.int64)
    op = edges[:, 2].astype(np.int64)
    op_masks = [op == a for a in range(M_op)]
    delta = 0.25

    best_obj = -float("inf")
    best_x = best_lam = best_b = best_w = None

    for _ in range(R_batch):
        x = rng.normal(0.0, 1.0, size=W)
        x -= np.mean(x)
        x /= max(float(np.std(x)), 1e-6)
        a_op = np.exp(rng.uniform(-0.1, 1.2, size=M_op))
        b_op = rng.normal(0.0, 0.2, size=M_op)
        w = np.ones(len(edges), dtype=np.float64)

        def _fit_ops(x_vec: np.ndarray, w_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            a_new = np.ones(M_op, dtype=np.float64)
            b_new = np.zeros(M_op, dtype=np.float64)
            for k, m in enumerate(op_masks):
                if not np.any(m):
                    continue
                xs = x_vec[src[m]]
                xd = x_vec[dst[m]]
                wk = w_vec[m]
                A = np.column_stack([xs, np.ones_like(xs)])
                AtW = A.T * wk[None, :]
                lhs = AtW @ A + 1e-6 * np.eye(2)
                rhs = AtW @ xd
                sol = np.linalg.solve(lhs, rhs)
                ak = float(np.clip(sol[0], 0.1, 20.0))
                bk = float(np.sum(wk * (xd - ak * xs)) / (np.sum(wk) + 1e-6))
                a_new[k] = ak
                b_new[k] = bk
            return a_new, b_new

        for _it in range(iters):
            a_op, b_op = _fit_ops(x, w)
            M = np.zeros((W, W), dtype=np.float64)
            rhs_x = np.zeros(W, dtype=np.float64)
            for e_i in range(len(edges)):
                s_i, d_i, o_i = int(src[e_i]), int(dst[e_i]), int(op[e_i])
                we = float(w[e_i])
                ao = float(a_op[o_i])
                bo = float(b_op[o_i])
                M[d_i, d_i] += we
                M[s_i, s_i] += we * ao * ao
                M[d_i, s_i] -= we * ao
                M[s_i, d_i] -= we * ao
                rhs_x[d_i] += we * bo
                rhs_x[s_i] -= we * ao * bo
            M += 1e-3 * np.eye(W)
            x_new = np.linalg.solve(M, rhs_x)
            x_new -= np.mean(x_new)
            std = float(np.std(x_new))
            if std > 1e-6:
                x_new /= std
            x = 0.5 * x + 0.5 * x_new
            x -= np.mean(x)
            x /= max(float(np.std(x)), 1e-6)
            res = x[dst] - (a_op[op] * x[src] + b_op[op])
            ad = np.abs(res)
            w = np.where(ad <= delta, 1.0, delta / np.maximum(ad, 1e-12))

        a_op, b_op = _fit_ops(x, w)
        res = x[dst] - (a_op[op] * x[src] + b_op[op])
        ad = np.abs(res)
        rho = np.where(ad <= delta, 0.5 * res * res, delta * (ad - 0.5 * delta))
        obj = -float(np.sum(rho))
        if obj > best_obj:
            best_obj = obj
            best_x = x.copy()
            best_lam = np.log(a_op)
            best_b = b_op.copy()
            best_w = w.copy()

    return {
        "x": best_x,
        "y": np.zeros(W, dtype=np.float64),
        "lam": best_lam,
        "b": best_b,
        "K": best_w,
        "F": best_obj,
    }

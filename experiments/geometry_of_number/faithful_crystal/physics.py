"""Living 3-sector Space + SO(D) Gauge + Foundation CLR + InfoNCE Self-Distinguishability engine for R-X10.

Implements the exact continuous-time gradient ascent verified in `FaithfulCrystal.lean`:
  F_InfoNCE(Q, R, K) = sum_{a,e} [K_{a,e} <q_v, R_a q_u> - U_r(K_{a,e})]
                       - (gamma1/2) ||sum_i q_i||^2
                       - (gamma2/(4N)) ||Q^T Q||_F^2
                       - (gamma_d/beta) sum_i log((1/N) sum_j exp(beta <q_i, q_j>))
using exact Cayley retraction on SO(D), tangent projection on S^(D-1), and RK2 midpoint stepping.
Zero neural networks, zero labels, zero coordinates.
"""
import numpy as np
from scipy.special import ive

from .world import require

_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)

LOCKED_PARAMS = dict(
    beta=8.0,
    dt=0.04,
    eta_R=1.2,
    eta_K=0.25,
    gamma1=0.2,
    K_init=1.0,
    k_floor=1e-9,
    refinement_dt=0.02,
    refinement_steps=5000,
    split_a=dict(
        gamma2=2.5,
        gamma_d=2.0,
        r_clr=6.0,
        steps=2500,
        n_restarts=5,
    ),
    split_b=dict(
        D=6,
        gamma2=1.5,
        gamma_d=1.5,
        r_clr=4.6,
        steps=2500,
        n_restarts=5,
        kick_eps=2.0,
        kick_steps=1200,
        shock_steps=2000,
    ),
    split_c=dict(
        gamma2=1.5,
        gamma_d=2.0,
        r_clr=4.6,
        steps=2500,
        n_restarts=5,
        intervention_step=1250,
    ),
)


def response_r0(k):
    """Exact Foundation 2D modified Bessel ratio R_0(k) = I_1(k) / I_0(k)."""
    k = np.asarray(k, dtype=np.float64)
    return np.where(k > 1e-9, ive(1, k) / ive(0, k), 0.5 * k * (1.0 - k * k / 8.0))


def maintenance_u(k, r_clr):
    """Exact Foundation CLR maintenance cost U_r(k) = int_0^k [2s / (r * R_0(s))] ds."""
    k = np.asarray(k, dtype=np.float64)
    if k.size == 0 or float(np.max(k)) <= 6.0:
        gx, gw = _GL16_X, _GL16_W
    else:
        gx, gw = _GL32_X, _GL32_W
    half = 0.5 * k[..., None]
    s = half * (gx + 1.0)
    r0 = np.where(s > 1e-9, ive(1, s) / ive(0, s), 0.5 * s * (1.0 - s * s / 8.0))
    r0_safe = np.where(s > 1e-9, r0, 1.0)
    integrand = np.where(s > 1e-9, 2.0 * s / (r_clr * r0_safe), 4.0 / r_clr)
    return np.sum(integrand * gw, axis=-1) * (0.5 * k)


def cayley_batch(Om, alpha):
    """Exact SO(D) Cayley retraction C = (I - alpha * Om)^-1 (I + alpha * Om) for batch (B, D, D)."""
    D = Om.shape[-1]
    eye = np.eye(D, dtype=np.float64)
    A = alpha * Om
    return np.linalg.solve(eye - A, eye + A)


def _rand_so_single(rng, D):
    A = rng.normal(size=(D, D))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs = np.where(signs == 0.0, 1.0, signs)
    Q = Q * signs[None, :]
    if np.linalg.det(Q) < 0.0:
        Q[:, 0] = -Q[:, 0]
    return Q


def _init_states(world_ids, N, D, n_ops, n_restarts, seed_tag):
    """Deterministic per-(world_id, restart) unit-sphere sites Q and SO(D) operators R."""
    W = len(world_ids)
    B = W * n_restarts
    Q = np.empty((B, N, D), dtype=np.float64)
    Rs = [np.empty((B, D, D), dtype=np.float64) for _ in range(n_ops)]
    for wi in range(W):
        wid = int(world_ids[wi])
        for r_idx in range(n_restarts):
            b = wi * n_restarts + r_idx
            rng = np.random.default_rng([int(seed_tag), wid, r_idx, int(D)])
            q = rng.normal(size=(N, D))
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            Q[b] = q
            for op in range(n_ops):
                Rs[op][b] = _rand_so_single(rng, D)
    return Q, Rs


def make_curvature_kick(world_ids, D, eps, seed_tag=7711):
    """Deterministic SO(D) curvature kick matrices U_w = Cayley(A_w, 0.5 * eps) for each world."""
    W = len(world_ids)
    A_batch = np.empty((W, D, D), dtype=np.float64)
    for w, wid in enumerate(world_ids):
        rng = np.random.default_rng([int(seed_tag), int(wid), int(D)])
        Z = rng.normal(size=(D, D))
        A = Z - Z.T
        nrm = float(np.linalg.norm(A, "fro"))
        require(nrm > 1e-12, "Degenerate skew kick matrix")
        A_batch[w] = A / nrm
    return cayley_batch(A_batch, 0.5 * float(eps))


def huber_loss_and_weights(res, delta):
    """Convex Huber M-estimator loss rho(r) and IRLS weight psi(r)/r for chordal residual r."""
    r = np.asarray(res, dtype=np.float64)
    d = float(delta)
    quad = r <= d
    loss = np.where(quad, 0.5 * r * r, d * (r - 0.5 * d))
    w = np.where(quad, 1.0, d / np.maximum(r, 1e-12))
    return loss, w


def tukey_loss_and_weights(res, delta):
    """Redescending Tukey biweight loss rho(r) and IRLS weight psi(r)/r for chordal residual r."""
    r = np.asarray(res, dtype=np.float64)
    c = float(delta)
    u = np.minimum(r / c, 1.0)
    one_m = 1.0 - u * u
    loss = (c * c / 6.0) * (1.0 - one_m ** 3)
    w = np.where(r < c, one_m * one_m, 0.0)
    return loss, w


def infonce_potential(Q, gamma_d, beta):
    """Exact InfoNCE self-distinguishability potential (gamma_d/beta) sum_i log((1/N) sum_j exp(beta <q_i,q_j>))."""
    if gamma_d == 0.0:
        return np.zeros(Q.shape[0], dtype=np.float64)
    G = np.einsum("bid,bjd->bij", Q, Q)
    bG = beta * G
    mx = np.max(bG, axis=-1)
    lse = mx + np.log(np.mean(np.exp(bG - mx[:, :, None]), axis=-1))
    return (gamma_d / beta) * np.sum(lse, axis=-1)


def compute_free_capital(Q, Rs, Ks, e_ops, gamma1, gamma2, gamma_d, beta, r_clr):
    """Exact 3-sector + InfoNCE Free Coherence Capital F_InfoNCE(Q, R, K) matching FaithfulCrystal.lean."""
    B, N, _ = Q.shape
    ar = np.arange(B)[:, None]
    edge_tot = np.zeros(B, dtype=np.float64)
    for op, e in enumerate(e_ops):
        Qu = Q[ar, e[:, :, 0]]
        Qv = Q[ar, e[:, :, 1]]
        QuR = np.einsum("bmd,bed->bme", Qu, Rs[op])
        c = np.sum(Qv * QuR, axis=-1)
        K = Ks[op]
        edge_tot += np.sum(K * c - maintenance_u(K, r_clr), axis=-1)
    ms = Q.sum(axis=1)
    dip = 0.5 * gamma1 * np.sum(ms * ms, axis=-1)
    QtQ = np.einsum("bni,bnj->bij", Q, Q)
    nem = 0.25 * (gamma2 / N) * np.sum(QtQ * QtQ, axis=(-2, -1))
    info = infonce_potential(Q, gamma_d, beta)
    return edge_tot - dip - nem - info


def compute_m_objective(Q, Rs, e_ops, mode, delta, gamma1, gamma2, gamma_d, beta):
    """Exact Riemannian M-estimator objective paired with identical InfoNCE + Nematic + centering regularizers."""
    B, N, _ = Q.shape
    ar = np.arange(B)[:, None]
    loss_tot = np.zeros(B, dtype=np.float64)
    for op, e in enumerate(e_ops):
        Qu = Q[ar, e[:, :, 0]]
        Qv = Q[ar, e[:, :, 1]]
        QuR = np.einsum("bmd,bed->bme", Qu, Rs[op])
        res = np.linalg.norm(Qv - QuR, axis=-1)
        if mode == "huber_flow":
            loss, _ = huber_loss_and_weights(res, delta)
        elif mode == "tukey_flow":
            loss, _ = tukey_loss_and_weights(res, delta)
        else:
            raise ValueError(f"Unsupported M-estimator mode: {mode}")
        loss_tot += np.sum(loss, axis=-1)
    ms = Q.sum(axis=1)
    dip = 0.5 * gamma1 * np.sum(ms * ms, axis=-1)
    QtQ = np.einsum("bni,bnj->bij", Q, Q)
    nem = 0.25 * (gamma2 / N) * np.sum(QtQ * QtQ, axis=(-2, -1))
    info = infonce_potential(Q, gamma_d, beta)
    return -loss_tot - dip - nem - info


def _build_onehot(e_ops, B, N):
    ar = np.arange(B)[:, None]
    OH_u, OH_v = [], []
    for e in e_ops:
        M = e.shape[1]
        mr = np.arange(M)[None, :]
        ou = np.zeros((B, M, N), dtype=np.float64)
        ov = np.zeros((B, M, N), dtype=np.float64)
        ou[ar, mr, e[:, :, 0]] = 1.0
        ov[ar, mr, e[:, :, 1]] = 1.0
        OH_u.append(ou)
        OH_v.append(ov)
    return OH_u, OH_v


def _integrate_loop(
    Q, Rs, Ks, e_ops, steps, dt, gamma1, gamma2, gamma_d, beta, eta_R, eta_K, r_clr,
    mode, ungated_c_drive, m_delta, k_floor, check_capital,
    freeze_r=False, intervention_step=None, world_ids=None, n_restarts=1, init_seed_tag=100,
):
    """Core RK2 + Cayley Lie-group integrator shared by Phase 1, forks, and Phase 2 shocks."""
    B, N, D = Q.shape
    n_ops = len(e_ops)
    M_obs = e_ops[0].shape[1]
    ar = np.arange(B)[:, None]
    OH_u, OH_v = _build_onehot(e_ops, B, N)
    is_m_flow = mode in ("huber_flow", "tukey_flow")
    is_intervention = mode in ("live_fork", "preserved_k_held", "scrambled_k_held", "restored_k")

    def eff_w(Qc, Rsc, Ksc):
        if not is_m_flow:
            return Ksc
        out = []
        for op, e in enumerate(e_ops):
            Qu = Qc[ar, e[:, :, 0]]
            Qv = Qc[ar, e[:, :, 1]]
            QuR = np.einsum("bmd,bed->bme", Qu, Rsc[op])
            res = np.linalg.norm(Qv - QuR, axis=-1)
            if mode == "huber_flow":
                _, w = huber_loss_and_weights(res, m_delta)
            else:
                _, w = tukey_loss_and_weights(res, m_delta)
            out.append(w)
        return out

    def derivs(Qc, Rsc, Ksc, k_mode):
        Ws = eff_w(Qc, Rsc, Ksc)
        gQ = np.zeros_like(Qc)
        Oms = []
        dKs = []
        for op, e in enumerate(e_ops):
            Qu = Qc[ar, e[:, :, 0]]
            Qv = Qc[ar, e[:, :, 1]]
            R = Rsc[op]
            W_op = Ws[op]
            QuR = np.einsum("bmd,bed->bme", Qu, R)
            QvRt = np.einsum("bmd,bde->bme", Qv, R)
            gQ += np.einsum("bmn,bmd->bnd", OH_v[op], W_op[:, :, None] * QuR)
            gQ += np.einsum("bmn,bmd->bnd", OH_u[op], W_op[:, :, None] * QvRt)
            if not freeze_r:
                M_mat = np.einsum("bmi,bmj->bij", W_op[:, :, None] * Qv, Qu)
                A_mat = np.einsum("bij,bkj->bik", M_mat, R)
                Oms.append(0.5 * (A_mat - np.swapaxes(A_mat, -1, -2)))
            if k_mode == "live":
                c = np.sum(Qv * QuR, axis=-1)
                dKs.append(eta_K * (response_r0(Ksc[op]) * c - 2.0 * Ksc[op] / r_clr))
            elif k_mode == "ungated_clr":
                dKs.append(eta_K * (response_r0(Ksc[op]) * ungated_c_drive - 2.0 * Ksc[op] / r_clr))
            else:
                dKs.append(None)

        if gamma1 != 0.0:
            gQ -= gamma1 * Qc.sum(axis=1, keepdims=True)
        if gamma2 != 0.0:
            QtQ = np.einsum("bni,bnj->bij", Qc, Qc)
            gQ -= (gamma2 / N) * np.einsum("bni,bij->bnj", Qc, QtQ)
        if gamma_d != 0.0:
            G = np.einsum("bid,bjd->bij", Qc, Qc)
            bG = beta * (G - np.max(G, axis=-1, keepdims=True))
            ex = np.exp(bG)
            P = ex / np.sum(ex, axis=-1, keepdims=True)
            gQ -= gamma_d * np.einsum("bij,bjd->bid", P + np.swapaxes(P, -1, -2), Qc)
        vQ = gQ - np.sum(Qc * gQ, axis=-1, keepdims=True) * Qc
        return vQ, Oms, dKs

    def eval_obj(Qc, Rsc, Ksc):
        if is_m_flow:
            return compute_m_objective(Qc, Rsc, e_ops, mode, m_delta, gamma1, gamma2, gamma_d, beta)
        return compute_free_capital(Qc, Rsc, Ksc, e_ops, gamma1, gamma2, gamma_d, beta, r_clr)

    F_start = eval_obj(Q, Rs, Ks)
    F_prev = F_start.copy() if check_capital else None
    sum_dF = np.zeros(B, dtype=np.float64) if check_capital else None
    min_dF_per_traj = np.full(B, np.inf, dtype=np.float64) if check_capital else None

    Q_at_int = R_at_int = K_at_int = F_at_int = None

    if mode in ("live", "abelian_so2", "frozen_r"):
        active_k_mode = "live"
    elif is_intervention:
        active_k_mode = "live"
    elif mode == "ungated_clr":
        active_k_mode = "ungated_clr"
    else:
        active_k_mode = "frozen_k"

    for step in range(steps):
        if is_intervention and step == intervention_step:
            Q_at_int = Q.copy()
            R_at_int = [R.copy() for R in Rs]
            K_at_int = [K.copy() for K in Ks]
            F_at_int = eval_obj(Q, Rs, Ks)
            if mode == "live_fork":
                active_k_mode = "live"
            elif mode == "preserved_k_held":
                active_k_mode = "frozen_k"
            elif mode == "scrambled_k_held":
                W = len(world_ids)
                for wi in range(W):
                    wid = int(world_ids[wi])
                    for r_idx in range(n_restarts):
                        b = wi * n_restarts + r_idx
                        srng = np.random.default_rng([9955, int(init_seed_tag), wid, r_idx])
                        for op in range(n_ops):
                            perm = srng.permutation(M_obs)
                            if M_obs > 1 and np.array_equal(perm, np.arange(M_obs)):
                                perm = np.roll(perm, 1)
                            Ks[op][b] = Ks[op][b, perm]
                active_k_mode = "frozen_k"
            elif mode == "restored_k":
                saved = [K.copy() for K in Ks]
                for op in range(n_ops):
                    Ks[op] = Ks[op][:, ::-1].copy()
                Ks = saved
                active_k_mode = "live"

        vQ1, Om1, dK1 = derivs(Q, Rs, Ks, active_k_mode)
        Q_mid = Q + 0.5 * dt * vQ1
        Q_mid /= np.linalg.norm(Q_mid, axis=-1, keepdims=True)
        if freeze_r:
            Rs_mid = Rs
        else:
            Rs_mid = [
                np.einsum("bij,bjk->bik", cayley_batch(Om1[op], 0.25 * dt * eta_R), Rs[op])
                for op in range(n_ops)
            ]
        Ks_mid = [
            np.maximum(Ks[op] + 0.5 * dt * dK1[op], k_floor) if dK1[op] is not None else Ks[op]
            for op in range(n_ops)
        ]

        vQ2, Om2, dK2 = derivs(Q_mid, Rs_mid, Ks_mid, active_k_mode)
        Q = Q + dt * vQ2
        Q /= np.linalg.norm(Q, axis=-1, keepdims=True)
        if not freeze_r:
            Rs = [
                np.einsum("bij,bjk->bik", cayley_batch(Om2[op], 0.5 * dt * eta_R), Rs[op])
                for op in range(n_ops)
            ]
        Ks = [
            np.maximum(Ks[op] + dt * dK2[op], k_floor) if dK2[op] is not None else Ks[op]
            for op in range(n_ops)
        ]

        if check_capital:
            F_now = eval_obj(Q, Rs, Ks)
            dF = F_now - F_prev
            sum_dF += dF
            min_dF_per_traj = np.minimum(min_dF_per_traj, dF)
            F_prev = F_now

    F_end = eval_obj(Q, Rs, Ks)
    Ws_end = eff_w(Q, Rs, Ks)

    # Geometric manifold integrity checks
    eye = np.eye(D, dtype=np.float64)
    ortho_err = 0.0
    det_err = 0.0
    for R in Rs:
        RtR = np.einsum("bji,bjk->bik", R, R)
        ortho_err = max(ortho_err, float(np.max(np.abs(RtR - eye))))
        det_err = max(det_err, float(np.max(np.abs(np.linalg.det(R) - 1.0))))
    norm_err = float(np.max(np.abs(np.linalg.norm(Q, axis=-1) - 1.0)))

    return dict(
        Q=Q, Rs=Rs, Ks=Ks, Ws=Ws_end, F_start=F_start, F_end=F_end,
        Q_at_int=Q_at_int, R_at_int=R_at_int, K_at_int=K_at_int, F_at_int=F_at_int,
        min_dF_per_traj=min_dF_per_traj,
        balance_err=float(np.max(np.abs((F_end - F_start) - sum_dF))) if check_capital else 0.0,
        ortho_err=ortho_err, det_err=det_err, norm_err=norm_err,
    )


def simulate_batch(
    public_obs, D, mode="live", steps=2500, dt=None, gamma1=None, gamma2=1.5, gamma_d=2.0,
    beta=None, eta_R=None, eta_K=None, r_clr=4.6, K_init=None, n_restarts=5, init_seed_tag=100,
    ungated_c_drive=0.85, m_delta=0.25, check_capital=False, intervention_step=None,
    select_at_intervention=False,
):
    """Run batched 3-sector living gauge lattice for W worlds x n_restarts trajectories."""
    valid_modes = {
        "live", "frozen_k", "ungated_clr", "abelian_so2", "frozen_r",
        "huber_flow", "tukey_flow",
        "live_fork", "preserved_k_held", "scrambled_k_held", "restored_k",
    }
    require(mode in valid_modes, f"Unknown mode: {mode}")
    dt = LOCKED_PARAMS["dt"] if dt is None else float(dt)
    gamma1 = LOCKED_PARAMS["gamma1"] if gamma1 is None else float(gamma1)
    beta = LOCKED_PARAMS["beta"] if beta is None else float(beta)
    eta_R = LOCKED_PARAMS["eta_R"] if eta_R is None else float(eta_R)
    eta_K = LOCKED_PARAMS["eta_K"] if eta_K is None else float(eta_K)
    K_init = LOCKED_PARAMS["K_init"] if K_init is None else float(K_init)
    k_floor = LOCKED_PARAMS["k_floor"]
    if mode == "abelian_so2":
        D = 2

    N = int(public_obs["N"])
    edges = public_obs["obs_edges"]
    world_ids = public_obs["world_ids"]
    W, n_ops, M_obs, _ = edges.shape
    B = W * n_restarts
    e_ops = [np.repeat(edges[:, op], n_restarts, axis=0) for op in range(n_ops)]
    Q, Rs = _init_states(world_ids, N, D, n_ops, n_restarts, init_seed_tag)
    Ks = [np.full((B, M_obs), K_init, dtype=np.float64) for _ in range(n_ops)]

    is_intervention = mode in ("live_fork", "preserved_k_held", "scrambled_k_held", "restored_k")
    if is_intervention or select_at_intervention:
        require(intervention_step is not None and 0 < intervention_step < steps,
                f"Invalid intervention_step={intervention_step}")

    res = _integrate_loop(
        Q=Q, Rs=Rs, Ks=Ks, e_ops=e_ops, steps=steps, dt=dt,
        gamma1=gamma1, gamma2=gamma2, gamma_d=gamma_d, beta=beta,
        eta_R=eta_R, eta_K=eta_K, r_clr=r_clr, mode=mode,
        ungated_c_drive=ungated_c_drive, m_delta=m_delta, k_floor=k_floor,
        check_capital=check_capital, freeze_r=(mode == "frozen_r"),
        intervention_step=intervention_step, world_ids=world_ids,
        n_restarts=n_restarts, init_seed_tag=init_seed_tag,
    )

    F_end_w = res["F_end"].reshape(W, n_restarts)
    F_start_w = res["F_start"].reshape(W, n_restarts)
    if select_at_intervention:
        F_sel_w = res["F_at_int"].reshape(W, n_restarts)
        best = np.argmax(F_sel_w, axis=1)
    else:
        best = np.argmax(F_end_w, axis=1)
    idx = np.arange(W) * n_restarts + best

    out = dict(
        Q=res["Q"][idx],
        R=np.stack([res["Rs"][op][idx] for op in range(n_ops)], axis=1),
        K=np.stack([res["Ks"][op][idx] for op in range(n_ops)], axis=1),
        W=np.stack([res["Ws"][op][idx] for op in range(n_ops)], axis=1),
        best_restart=best.astype(np.int64),
        F_start=F_start_w[np.arange(W), best],
        F_end=F_end_w[np.arange(W), best],
        F_end_all=F_end_w,
        ortho_err=np.float64(res["ortho_err"]),
        det_err=np.float64(res["det_err"]),
        norm_err=np.float64(res["norm_err"]),
        balance_err=np.float64(res["balance_err"]),
        min_dF_all=np.float64(np.min(res["min_dF_per_traj"])) if check_capital else np.float64(0.0),
        min_dF_selected=np.float64(np.min(res["min_dF_per_traj"][idx])) if check_capital else np.float64(0.0),
    )
    if res["Q_at_int"] is not None:
        out["Q_at_int"] = res["Q_at_int"][idx]
        out["R_at_int"] = np.stack([res["R_at_int"][op][idx] for op in range(n_ops)], axis=1)
        out["K_at_int"] = np.stack([res["K_at_int"][op][idx] for op in range(n_ops)], axis=1)
        out["F_at_int"] = res["F_at_int"].reshape(W, n_restarts)[np.arange(W), best]
        out["F_at_int_all"] = res["F_at_int"].reshape(W, n_restarts)
    return out


def simulate_from_snapshot(
    edges, Q_init, R_init, K_init, mode="live", steps=2000, dt=None,
    gamma1=None, gamma2=1.5, gamma_d=1.5, beta=None, eta_R=None, eta_K=None, r_clr=4.6,
    ungated_c_drive=0.85, m_delta=0.25, check_capital=False, restore_verify=False,
):
    """Continue evolution from an exact bit-identical pre-shock snapshot (Q_init, R_init, K_init)."""
    valid_modes = {"live", "frozen_k", "ungated_clr", "frozen_r", "huber_flow"}
    require(mode in valid_modes, f"Unknown snapshot continuation mode: {mode}")
    dt = LOCKED_PARAMS["dt"] if dt is None else float(dt)
    gamma1 = LOCKED_PARAMS["gamma1"] if gamma1 is None else float(gamma1)
    beta = LOCKED_PARAMS["beta"] if beta is None else float(beta)
    eta_R = LOCKED_PARAMS["eta_R"] if eta_R is None else float(eta_R)
    eta_K = LOCKED_PARAMS["eta_K"] if eta_K is None else float(eta_K)
    k_floor = LOCKED_PARAMS["k_floor"]

    W, n_ops, M_obs, _ = edges.shape
    e_ops = [edges[:, op] for op in range(n_ops)]
    Q = Q_init.copy()
    Rs = [R_init[:, op].copy() for op in range(n_ops)]
    Ks = [K_init[:, op].copy() for op in range(n_ops)]

    if restore_verify:
        saved = [K.copy() for K in Ks]
        for op in range(n_ops):
            Ks[op] = Ks[op][:, ::-1].copy()
        Ks = saved

    res = _integrate_loop(
        Q=Q, Rs=Rs, Ks=Ks, e_ops=e_ops, steps=steps, dt=dt,
        gamma1=gamma1, gamma2=gamma2, gamma_d=gamma_d, beta=beta,
        eta_R=eta_R, eta_K=eta_K, r_clr=r_clr, mode=mode,
        ungated_c_drive=ungated_c_drive, m_delta=m_delta, k_floor=k_floor,
        check_capital=check_capital, freeze_r=(mode == "frozen_r"),
    )
    return dict(
        Q=res["Q"],
        R=np.stack(res["Rs"], axis=1),
        K=np.stack(res["Ks"], axis=1),
        W=np.stack(res["Ws"], axis=1),
        Q_pre=Q_init.copy(),
        R_pre=R_init.copy(),
        K_pre=K_init.copy(),
        F_start=res["F_start"],
        F_end=res["F_end"],
        ortho_err=np.float64(res["ortho_err"]),
        det_err=np.float64(res["det_err"]),
        norm_err=np.float64(res["norm_err"]),
        balance_err=np.float64(res["balance_err"]),
        min_dF_all=np.float64(np.min(res["min_dF_per_traj"])) if check_capital else np.float64(0.0),
    )

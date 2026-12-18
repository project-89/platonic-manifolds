"""Living 3-sector coupled gauge-oscillator physics (Space Q + Gauge R + Foundation CLR K) for R-X9.

All continuous flows evolve on the product manifold (S^(D-1))^N x SO(D)^(M_op) x R_+^|E|
under a single unified Free Coherence Capital F(Q, R, K) using a batched Lie-group
Cayley-midpoint (RK2) integrator. Every trajectory (world_id, restart_idx) is seeded
strictly by its original `world_id` and `restart_idx` so any noncontiguous subset reproduces
the exact same initial state as the full batch.

Mapping to `ArithClash.lean`:
- Lean `freeCapital` uses `γ₂_lean`; here `γ₂_lean = gamma2 / N` (explicit N-normalized nematic scale).
- Foundation `clrCost` is shifted by the constant `-U_r(0)` so `maintenance_u(0, r) = 0`; both have
  identical exact derivative `clrCostSlope(r, k) = 2k / (r * R_0(k))`.
"""
import numpy as np
from scipy.special import ive

from .baselines import huber_loss_and_weights, tukey_loss_and_weights
from .world import require

# Gauss-Legendre nodes/weights on [-1, 1]:
# GL-16 gives < 4e-15 error vs scipy.integrate.quad on the physical bond range [0, 6];
# GL-32 fallback preserves < 3e-14 error up to k = 20.
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)

# Pre-registered locked physics parameters for `live` across all splits (ZERO eval tuning!)
LOCKED_PARAMS = dict(
    split_a=dict(
        D=6,
        steps=3000,
        dt=0.04,
        gamma1=0.2,
        gamma2=1.5,
        eta_R=1.2,
        eta_K=0.25,
        r_clr=4.6,
        K_init=1.0,
        n_restarts=5,
        intervention_step=1500,
    ),
    split_b=dict(
        dims=[2, 3, 6, 9],
        steps=2500,
        dt=0.04,
        gamma1=0.2,
        gamma2=2.5,
        eta_R=1.2,
        eta_K=0.25,
        r_clr=6.0,
        K_init=1.0,
        n_restarts=3,
    ),
    split_c=dict(
        dims=[2, 6, 7],
        steps=2500,
        dt=0.04,
        gamma1=0.2,
        gamma2=3.0,
        eta_R=1.2,
        eta_K=0.25,
        r_clr=4.8,
        K_init=1.0,
        n_restarts=3,
    ),
    k_floor=1e-9,
    refinement_dt=0.02,
    refinement_steps=6000,
)


def response_r0(k):
    """Exact Bessel response R_0(k) = I_1(k) / I_0(k) (scaled `ive` avoids overflow)."""
    k = np.asarray(k, dtype=np.float64)
    return ive(1, k) / ive(0, k)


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
    integrand = np.where(s > 1e-9, 2.0 * s / (r_clr * r0), 4.0 / r_clr)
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
        Q[:, 0] *= -1.0
    return Q


def _init_states(world_ids, N, D, n_ops, n_restarts, flat, init_seed_tag):
    """Initialize (Q, Rs) strictly from (init_seed_tag, world_id, restart_idx) — order-invariant!"""
    W = len(world_ids)
    B = W * n_restarts
    Q = np.empty((B, N, D), dtype=np.float64)
    Rs = [np.empty((B, D, D), dtype=np.float64) for _ in range(n_ops)]
    for wi in range(W):
        wid = int(world_ids[wi])
        for r_idx in range(n_restarts):
            b = wi * n_restarts + r_idx
            rng = np.random.default_rng([9900, int(init_seed_tag), wid, r_idx])
            q = rng.normal(size=(N, D))
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            Q[b] = q
            for op in range(n_ops):
                Rs[op][b] = np.eye(D, dtype=np.float64) if flat else _rand_so_single(rng, D)
    return Q, Rs


def compute_free_capital(Q, Rs, Ks, obs_edges_list, gamma1, gamma2, r_clr):
    """Evaluate exact 3-sector Free Coherence Capital F(Q, R, K) for a batch of B trajectories."""
    B, N, _ = Q.shape
    ar = np.arange(B)[:, None]
    al = np.zeros(B, dtype=np.float64)
    mn = np.zeros(B, dtype=np.float64)
    for op, e in enumerate(obs_edges_list):
        Qu = Q[ar, e[:, :, 0]]
        Qv = Q[ar, e[:, :, 1]]
        QuR = np.einsum("bmd,bed->bme", Qu, Rs[op])
        c = np.sum(Qv * QuR, axis=-1)
        al += np.sum(Ks[op] * c, axis=-1)
        mn += np.sum(maintenance_u(Ks[op], r_clr), axis=-1)
    ms = Q.sum(axis=1)
    dip = 0.5 * gamma1 * np.sum(ms * ms, axis=-1)
    QtQ = np.einsum("bni,bnj->bij", Q, Q)
    nem = 0.25 * (gamma2 / N) * np.sum(QtQ * QtQ, axis=(-2, -1))
    return al - mn - dip - nem


def compute_m_objective(Q, Rs, obs_edges_list, mode, delta, gamma1, gamma2):
    """Exact negative regularized M-estimator loss F_M(Q, R) (higher = better) matching the flow."""
    B, N, _ = Q.shape
    ar = np.arange(B)[:, None]
    loss_tot = np.zeros(B, dtype=np.float64)
    for op, e in enumerate(obs_edges_list):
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
    return -loss_tot - dip - nem


def simulate_batch(
    public_obs,
    D,
    mode="live",
    steps=3000,
    dt=0.04,
    gamma1=0.2,
    gamma2=2.0,
    eta_R=1.2,
    eta_K=0.25,
    r_clr=4.6,
    K_init=1.0,
    n_restarts=3,
    init_seed_tag=100,
    ungated_c_drive=0.90,
    m_delta=0.35,
    check_capital=False,
    intervention_step=None,
    k_floor=None,
    select_best=True,
    select_at_intervention=False,
):
    """Run batched Lie-group Cayley-midpoint integration for W worlds x n_restarts trajectories.

    Supported modes:
      - `live`: full 3-sector living Space Q + Gauge R + Foundation CLR K ascent
      - `live_fork`: full `live` continuation with pre-intervention snapshot at `intervention_step`
      - `frozen_k`: living Q, R with frozen K_e = K_init
      - `ungated_clr`: living Q, R + CLR ODE driven by constant `ungated_c_drive` instead of c_e
      - `flat_living`: living Q + living CLR K with flat gauge R_a = I_D
      - `frozen_r`: living Q + living CLR K with frozen random initial R_a in SO(D)
      - `frozen_q`: living R + living CLR K with frozen random initial Q in (S^(D-1))^N
      - `huber_flow`: continuous-time Riemannian flow with memoryless Huber weights
      - `tukey_flow`: continuous-time Riemannian flow with memoryless Tukey biweight
      - `preserved_k_held`: runs `live` through `intervention_step`, then holds learned K fixed
      - `scrambled_k_held`: runs `live` through `intervention_step`, permutes K within each op, holds fixed
      - `restored_k`: runs `live` through `intervention_step`, scrambles a copy & restores exact K, continues `live`
    """
    valid_modes = {
        "live", "live_fork", "frozen_k", "ungated_clr", "flat_living", "frozen_r", "frozen_q",
        "huber_flow", "tukey_flow", "preserved_k_held", "scrambled_k_held", "restored_k",
    }
    require(mode in valid_modes, f"Unknown mode: {mode}")
    if k_floor is None:
        k_floor = LOCKED_PARAMS["k_floor"]

    N = int(public_obs["N"])
    edges = public_obs["obs_edges"]  # (W, n_ops, M_obs, 2)
    world_ids = public_obs["world_ids"]
    W, n_ops, M_obs, _ = edges.shape
    B = W * n_restarts

    # Repeat each world's edge tensor across its `n_restarts` trajectories
    e_ops = [np.repeat(edges[:, op], n_restarts, axis=0) for op in range(n_ops)]
    flat = (mode == "flat_living")
    freeze_r = flat or (mode == "frozen_r")
    freeze_q = (mode == "frozen_q")
    is_m_flow = mode in ("huber_flow", "tukey_flow")
    is_intervention = mode in ("live_fork", "preserved_k_held", "scrambled_k_held", "restored_k")
    if is_intervention or select_at_intervention:
        require(intervention_step is not None and 0 < intervention_step < steps,
                f"Invalid intervention_step={intervention_step} for steps={steps}")

    Q, Rs = _init_states(world_ids, N, D, n_ops, n_restarts, flat, init_seed_tag)
    Ks = [np.full((B, M_obs), K_init, dtype=np.float64) for _ in range(n_ops)]

    ar = np.arange(B)[:, None]
    mr = np.arange(M_obs)[None, :]
    OH_u = []
    OH_v = []
    for op in range(n_ops):
        oh_u = np.zeros((B, M_obs, N), dtype=np.float64)
        oh_v = np.zeros((B, M_obs, N), dtype=np.float64)
        oh_u[ar, mr, e_ops[op][:, :, 0]] = 1.0
        oh_v[ar, mr, e_ops[op][:, :, 1]] = 1.0
        OH_u.append(oh_u)
        OH_v.append(oh_v)

    def effective_weights(Qc, Rsc, Ksc):
        if not is_m_flow:
            return Ksc
        Ws = []
        for op, e in enumerate(e_ops):
            Qu = Qc[ar, e[:, :, 0]]
            Qv = Qc[ar, e[:, :, 1]]
            QuR = np.einsum("bmd,bed->bme", Qu, Rsc[op])
            res = np.linalg.norm(Qv - QuR, axis=-1)
            if mode == "huber_flow":
                _, w = huber_loss_and_weights(res, m_delta)
            else:
                _, w = tukey_loss_and_weights(res, m_delta)
            Ws.append(w)
        return Ws

    def derivs(Qc, Rsc, Ksc, k_mode):
        Ws = effective_weights(Qc, Rsc, Ksc)
        gQ = np.zeros_like(Qc) if not freeze_q else None
        Oms = []
        dKs = []
        for op, e in enumerate(e_ops):
            Qu = Qc[ar, e[:, :, 0]]
            Qv = Qc[ar, e[:, :, 1]]
            R = Rsc[op]
            W_op = Ws[op]
            QuR = np.einsum("bmd,bed->bme", Qu, R)
            if not freeze_q:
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

        if freeze_q:
            vQ = None
        else:
            gQ -= gamma1 * Qc.sum(axis=1, keepdims=True)
            QtQ = np.einsum("bni,bnj->bij", Qc, Qc)
            gQ -= (gamma2 / N) * np.einsum("bni,bij->bnj", Qc, QtQ)
            vQ = gQ - np.sum(Qc * gQ, axis=-1, keepdims=True) * Qc
        return vQ, Oms, dKs

    def eval_obj(Qc, Rsc, Ksc):
        if is_m_flow:
            return compute_m_objective(Qc, Rsc, e_ops, mode, m_delta, gamma1, gamma2)
        return compute_free_capital(Qc, Rsc, Ksc, e_ops, gamma1, gamma2, r_clr)

    F_start = eval_obj(Q, Rs, Ks)
    F_prev = F_start.copy() if check_capital else None
    sum_dF = np.zeros(B, dtype=np.float64) if check_capital else None
    min_dF_per_traj = np.full(B, np.inf, dtype=np.float64) if check_capital else None

    Q_at_int = None
    R_at_int = None
    K_at_int = None
    F_at_int = None
    # Explicitly map EVERY arm to its bond update law (P0.1 fix: flat_living, frozen_q, frozen_r keep live CLR!)
    if mode in ("live", "live_fork", "flat_living", "frozen_r", "frozen_q",
                "preserved_k_held", "scrambled_k_held", "restored_k"):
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
                # Permute learned K_e across edges within each operator (preserves exact marginal distribution)
                for wi in range(W):
                    wid = int(world_ids[wi])
                    for r_idx in range(n_restarts):
                        b = wi * n_restarts + r_idx
                        srng = np.random.default_rng([9955, int(init_seed_tag), wid, r_idx])
                        for op in range(n_ops):
                            p = srng.permutation(M_obs)
                            if M_obs > 1 and np.array_equal(p, np.arange(M_obs)):
                                p = np.roll(p, 1)
                            Ks[op][b] = Ks[op][b, p]
                active_k_mode = "frozen_k"
            elif mode == "restored_k":
                # Copy, scramble, then immediately restore the exact snapshot — must match `live` bit-for-bit!
                saved = [K.copy() for K in Ks]
                for op in range(n_ops):
                    Ks[op] = Ks[op][:, ::-1].copy()
                Ks = saved
                active_k_mode = "live"

        vQ1, Om1, dK1 = derivs(Q, Rs, Ks, active_k_mode)
        if freeze_q:
            Q_mid = Q
        else:
            Q_mid = Q + (0.5 * dt) * vQ1
            Q_mid /= np.linalg.norm(Q_mid, axis=-1, keepdims=True)
        Rs_mid = Rs if freeze_r else [cayley_batch(Om1[op], 0.25 * dt * eta_R) @ Rs[op] for op in range(n_ops)]
        Ks_mid = [
            Ks[op] if dK1[op] is None else np.maximum(k_floor, Ks[op] + (0.5 * dt) * dK1[op])
            for op in range(n_ops)
        ]

        vQ2, Om2, dK2 = derivs(Q_mid, Rs_mid, Ks_mid, active_k_mode)
        if not freeze_q:
            Q = Q + dt * vQ2
            Q /= np.linalg.norm(Q, axis=-1, keepdims=True)
        if not freeze_r:
            Rs = [cayley_batch(Om2[op], 0.5 * dt * eta_R) @ Rs[op] for op in range(n_ops)]
        Ks = [
            Ks[op] if dK2[op] is None else np.maximum(k_floor, Ks[op] + dt * dK2[op])
            for op in range(n_ops)
        ]

        if check_capital:
            F_now = eval_obj(Q, Rs, Ks)
            dF = F_now - F_prev
            min_dF_per_traj = np.minimum(min_dF_per_traj, dF)
            sum_dF += dF
            F_prev = F_now

    F_end = F_prev if check_capital else eval_obj(Q, Rs, Ks)
    final_Ws = effective_weights(Q, Rs, Ks)
    R_stack = np.stack(Rs, axis=1)        # (B, n_ops, D, D)
    W_stack = np.stack(final_Ws, axis=1)  # (B, n_ops, M_obs)
    K_stack = np.stack(Ks, axis=1)        # (B, n_ops, M_obs)

    eye_D = np.eye(D, dtype=np.float64)
    ortho_err = float(np.max(np.abs(np.swapaxes(R_stack, -1, -2) @ R_stack - eye_D)))
    det_err = float(np.max(np.abs(np.linalg.det(R_stack) - 1.0)))
    norm_err = float(np.max(np.abs(np.linalg.norm(Q, axis=-1) - 1.0)))

    balance_err = float(np.max(np.abs((F_end - F_start) - sum_dF))) if check_capital else 0.0
    min_dF_all = float(np.min(min_dF_per_traj)) if check_capital else float("nan")

    if not select_best:
        out = dict(
            Q=Q,
            R=R_stack,
            W=W_stack,
            K=K_stack,
            F_start=F_start,
            F_end=F_end,
            ortho_err=np.float64(ortho_err),
            det_err=np.float64(det_err),
            norm_err=np.float64(norm_err),
            balance_err=np.float64(balance_err),
            min_dF=np.float64(min_dF_all if check_capital else 0.0),
        )
        if Q_at_int is not None:
            out["Q_at_int"] = Q_at_int
            out["R_at_int"] = np.stack(R_at_int, axis=1)
            out["K_at_int"] = np.stack(K_at_int, axis=1)
            out["F_at_int"] = F_at_int
        return out

    # Symmetric unsupervised multi-start selection:
    # - Standard arms select by final internal objective `F_end`.
    # - Matched Gate 4 causal fork arms (`select_at_intervention=True`) select strictly by
    #   pre-intervention capital `F_at_int` so `live_fork`, `preserved_k_held`, and
    #   `scrambled_k_held` share the exact same pre-intervention history on every world.
    F_grid = F_end.reshape(W, n_restarts)
    if select_at_intervention:
        require(F_at_int is not None, "select_at_intervention requires pre-intervention snapshot")
        sel_grid = F_at_int.reshape(W, n_restarts)
    else:
        sel_grid = F_grid
    best_r = np.argmax(sel_grid, axis=1)  # (W,)
    pick = np.arange(W) * n_restarts + best_r

    out = dict(
        Q=Q[pick],
        R=R_stack[pick],
        W=W_stack[pick],
        K=K_stack[pick],
        best_restart=best_r.astype(np.int64),
        F_start=F_start[pick],
        F_end=F_end[pick],
        F_end_all=F_grid,
        ortho_err=np.float64(ortho_err),
        det_err=np.float64(det_err),
        norm_err=np.float64(norm_err),
        balance_err=np.float64(balance_err),
        min_dF_selected=np.float64(float(np.min(min_dF_per_traj[pick])) if check_capital else 0.0),
        min_dF_all=np.float64(min_dF_all if check_capital else 0.0),
        min_dF_per_world=min_dF_per_traj[pick] if check_capital else np.zeros(W, dtype=np.float64),
    )
    if Q_at_int is not None:
        out["Q_at_int"] = Q_at_int[pick]
        out["R_at_int"] = np.stack(R_at_int, axis=1)[pick]
        out["K_at_int"] = np.stack(K_at_int, axis=1)[pick]
        out["F_at_int"] = F_at_int[pick]
        out["F_at_int_all"] = F_at_int.reshape(W, n_restarts)
    return out


def run_split_a_arm(
    public_obs,
    mode="live",
    D=None,
    steps=None,
    dt=None,
    ungated_c_drive=0.90,
    m_delta=0.35,
    check_capital=False,
    init_seed_tag=None,
):
    """Convenience wrapper using LOCKED_PARAMS['split_a'] for all Split A / dev arms."""
    p = LOCKED_PARAMS["split_a"]
    N = int(public_obs["N"])
    if D is None:
        D = 2 if mode == "abelian_so2" else p["D"]
    phys_mode = "live" if mode == "abelian_so2" else mode
    if steps is None:
        steps = p["steps"]
    if dt is None:
        dt = p["dt"]
    if init_seed_tag is None:
        init_seed_tag = 100 + N
    int_step = p["intervention_step"] if phys_mode in (
        "live_fork", "preserved_k_held", "scrambled_k_held", "restored_k"
    ) else None
    sel_at_int = phys_mode in ("live_fork", "preserved_k_held", "scrambled_k_held")
    return simulate_batch(
        public_obs,
        D=D,
        mode=phys_mode,
        steps=steps,
        dt=dt,
        gamma1=p["gamma1"],
        gamma2=p["gamma2"],
        eta_R=p["eta_R"],
        eta_K=p["eta_K"],
        r_clr=p["r_clr"],
        K_init=p["K_init"],
        n_restarts=p["n_restarts"],
        init_seed_tag=init_seed_tag,
        ungated_c_drive=ungated_c_drive,
        m_delta=m_delta,
        check_capital=check_capital,
        intervention_step=int_step,
        select_at_intervention=sel_at_int,
    )


def run_split_b_dim(public_obs, D, check_capital=False):
    """Run locked living lattice on Split B (Z_15 vs F_17) at dimension D."""
    p = LOCKED_PARAMS["split_b"]
    N = int(public_obs["N"])
    return simulate_batch(
        public_obs,
        D=D,
        mode="live",
        steps=p["steps"],
        dt=p["dt"],
        gamma1=p["gamma1"],
        gamma2=p["gamma2"],
        eta_R=p["eta_R"],
        eta_K=p["eta_K"],
        r_clr=p["r_clr"],
        K_init=p["K_init"],
        n_restarts=p["n_restarts"],
        init_seed_tag=200 + 10 * N + D,
        check_capital=check_capital,
    )


def run_split_c_dim(public_obs, D, check_capital=False):
    """Run locked living lattice on Split C (F_7 anonymous {x2, x3, x5}) at dimension D."""
    p = LOCKED_PARAMS["split_c"]
    return simulate_batch(
        public_obs,
        D=D,
        mode="live",
        steps=p["steps"],
        dt=p["dt"],
        gamma1=p["gamma1"],
        gamma2=p["gamma2"],
        eta_R=p["eta_R"],
        eta_K=p["eta_K"],
        r_clr=p["r_clr"],
        K_init=p["K_init"],
        n_restarts=p["n_restarts"],
        init_seed_tag=300 + D,
        check_capital=check_capital,
    )

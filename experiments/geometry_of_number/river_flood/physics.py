"""Pure coupled living-lattice physics (S^3 CliffordMotherPrimitive + Nematic Lohe
+ shifted-nucleation CliffordCLR + living Kuramoto posture oscillator).

Zero neural networks, zero EWMA in the living organism, zero access to private
world labels, permutations, modes, or future transitions.
"""
import numpy as np
from scipy.special import i0e, i1e, roots_legendre

from .world import N, PRE_FLOOD_T, POST_FLOOD_T, require

_GL_X, _GL_W = roots_legendre(24)

# Locked physical constants (pre-registered in PROTOCOL.md; never tuned on eval)
LOCKED_PARAMS = dict(
    D=4,
    g1=0.5,
    g2=0.5,
    k_obs=1.5,
    eta_obs=5.0,
    r=12.0,
    dt_align=0.8,
    dt_clr=0.6,
    dt_relax=1.0,
    k_post=0.22,
    k_zero=0.05,
    beta_read=4.0,
    substeps=12,
    posture_substeps=4,
)


def response_s3(k):
    """Exact S^3 quaternion response I_2(2k)/I_1(2k) with continued-fraction continuation near 0."""
    arr = np.asarray(k, dtype=np.float64)
    small = arr < 0.02
    z = np.maximum(arr, 0.02)
    res = i0e(2.0 * z) / i1e(2.0 * z) - 1.0 / z
    if np.any(small):
        u = arr[small]
        v = u * u
        res = np.array(res, dtype=np.float64, copy=True)
        res[small] = u / (2.0 + v / (3.0 + v / (4.0 + v / (5.0 + v / 6.0))))
    return res


def maintenance_cost(k, k_obs, r):
    """Exact integral U_obs(k) = int_0^k 2s / (r * R_S3(s + k_obs)) ds via 24-pt Gauss-Legendre."""
    arr = np.asarray(k, dtype=np.float64)
    half = 0.5 * arr
    s = half[..., None] * (_GL_X + 1.0)
    integrand = (2.0 * s) / (r * response_s3(s + k_obs))
    return half * np.sum(integrand * _GL_W, axis=-1)


def manifold_free_capital(Q, K, g1, g2, u, v, k_obs, r, k_obs_ref=None, maint_total=None):
    """Consistent global free coherence capital F_man(Q, K; u, v, k_obs) across all stages:
      F_man = 0.5 * sum_{i,j} K_ij <q_i, q_j> + k_obs * <q_u, q_v>
              - 0.5 * g1 * ||sum_i q_i||^2 - 0.25 * g2 * ||Q^T Q||_F^2
              - 0.5 * sum_{i,j} U_obs(K_ij; k_obs_ref, r)
    Because U_obs uses a single fixed reference k_obs_ref on all bonds (and non-active
    bonds have dK = 0), this single global functional is well-defined across Stages 1, 2, 3
    and across encounters with exact external work at every handoff.
    """
    ref = float(LOCKED_PARAMS["k_obs"] if k_obs_ref is None else k_obs_ref)
    ar = np.arange(len(Q))
    G = np.einsum("bid,bjd->bij", Q, Q)
    align = 0.5 * np.sum(K * G, axis=(1, 2))
    if k_obs > 0.0:
        align = align + k_obs * G[ar, u, v]
    sum_q = Q.sum(axis=1)
    dip = 0.5 * g1 * np.sum(sum_q * sum_q, axis=-1)
    M2 = np.swapaxes(Q, 1, 2) @ Q
    nem = 0.25 * g2 * np.sum(M2 * M2, axis=(1, 2))
    if maint_total is None:
        maint = np.zeros(len(Q), dtype=np.float64)
        nz = K > 0.0
        if np.any(nz):
            U_nz = np.zeros_like(K)
            U_nz[nz] = maintenance_cost(K[nz], ref, r)
            maint = 0.5 * np.sum(U_nz, axis=(1, 2))
    else:
        maint = maint_total
    return align - dip - nem - maint


def posture_free_capital(psi, c_obs, k_post, k_zero):
    """Exact posture oscillator free capital F_post(psi; c) = k_post cos(psi - c) + k_zero cos(psi)."""
    return k_post * np.cos(psi - c_obs) + k_zero * np.cos(psi)


def _unit_sphere(Q):
    norms = np.linalg.norm(Q, axis=-1, keepdims=True)
    require(np.all(norms > 1e-12), "Zero spin norm")
    return Q / norms


def simulate_living(
    walks,
    mode="live",
    substeps=None,
    episode_ids=None,
    hebbian_delta=0.8,
    ewma_hebbian_alpha=0.05,
    ewma_hebbian_delta=0.8,
    ungated_drive=1.0,
    init_seed=4201,
    scramble_seed=7701,
    params=None,
):
    """Run the pure coupled living organism or one of its causal ablations on anonymous `walks`.

    Supported `mode` values:
      - 'live'          : full S^3 Nematic Lohe + shifted-nucleation CliffordCLR + Kuramoto posture
      - 'ungated_clr'   : matched continuous RK4 + same R_S3 mobility & maintenance, replacing ONLY
                          the alignment cosine <q_u, q_v> by constant `ungated_drive`
      - 'hebbian'       : ungated cumulative bond increment +delta_H
      - 'ewma_hebbian'  : forgetting ungated bonds K <- (1-alpha_H) K + delta_H
      - 'frozen_k'      : eta = 0, K == 0 throughout (spins still evolve under k_obs + Nematic Lohe)
      - 'frozen_q'      : dQ == 0 throughout (spins frozen at initial S^3 points; CliffordCLR runs)
      - 'mean_matched_k': after completing transition PRE_FLOOD_T (t=44), replace all off-diagonal
                          K_ij by episode mean K_bar before forecasting t=45
      - 'scrambled_k'   : after completing t=44, permute upper-triangle bond ownership across edges
      - 'restored_k'    : scramble then immediately apply exact inverse permutation after t=44
    """
    valid_modes = (
        "live", "ungated_clr", "hebbian", "ewma_hebbian", "frozen_k", "frozen_q",
        "mean_matched_k", "scrambled_k", "restored_k",
    )
    require(mode in valid_modes, f"Invalid mode {mode}")
    cfg = dict(LOCKED_PARAMS if params is None else params)
    if substeps is not None:
        cfg["substeps"] = int(substeps)

    D = int(cfg["D"])
    g1 = float(cfg["g1"])
    g2 = float(cfg["g2"])
    k_obs = float(cfg["k_obs"])
    eta_obs = float(cfg["eta_obs"])
    r = float(cfg["r"])
    dt_align = float(cfg["dt_align"])
    dt_clr = float(cfg["dt_clr"])
    dt_relax = float(cfg["dt_relax"])
    k_post = float(cfg["k_post"])
    k_zero = float(cfg["k_zero"])
    beta_read = float(cfg["beta_read"])
    S = int(cfg["substeps"])
    Sp = int(cfg["posture_substeps"])

    n, T1 = walks.shape
    horizon = T1 - 1
    require(walks.ndim == 2 and horizon >= POST_FLOOD_T + 1, "Unexpected walk shape")

    if episode_ids is None:
        ep_ids = np.arange(n, dtype=np.int64)
    else:
        ep_ids = np.asarray(episode_ids, dtype=np.int64)
        require(ep_ids.shape == (n,), "episode_ids shape mismatch")

    # Deterministic per-episode S^3 initialization bound to original episode_ids
    Q = np.zeros((n, N, D), dtype=np.float64)
    for i in range(n):
        rng_i = np.random.default_rng([int(init_seed), int(ep_ids[i])])
        Q[i] = _unit_sphere(rng_i.normal(size=(N, D)))

    K = np.zeros((n, N, N), dtype=np.float64)
    U_mat = np.zeros((n, N, N), dtype=np.float64)
    maint_total = np.zeros(n, dtype=np.float64)

    def sync_maint_edge(u_idx, v_idx):
        nonlocal maint_total
        u_new = maintenance_cost(K[ar, u_idx, v_idx], k_obs, r)
        u_old = U_mat[ar, u_idx, v_idx]
        maint_total = maint_total + (u_new - u_old)
        U_mat[ar, u_idx, v_idx] = u_new
        U_mat[ar, v_idx, u_idx] = u_new

    def sync_maint_full():
        nonlocal maint_total
        U_mat.fill(0.0)
        nz = K > 0.0
        if np.any(nz):
            U_mat[nz] = maintenance_cost(K[nz], k_obs, r)
        maint_total = 0.5 * np.sum(U_mat, axis=(1, 2))

    psi = np.zeros(n, dtype=np.float64)
    c_prev = np.zeros(n, dtype=np.float64)
    pred = np.zeros((n, horizon, N), dtype=np.float64)
    posture_trace = np.zeros((n, horizon), dtype=np.float64)
    ar = np.arange(n)

    # Encounter-level microscopic diagnostics (P1.4): pre-stage1 cosine, pre-stage2 cosine,
    # unbonded-before flag, and bond strength after stage2
    enc_c_pre_s1 = np.zeros((n, horizon), dtype=np.float64)
    enc_c_pre_s2 = np.zeros((n, horizon), dtype=np.float64)
    enc_k_before = np.zeros((n, horizon), dtype=np.float64)
    enc_k_after = np.zeros((n, horizon), dtype=np.float64)

    Q_pre = np.zeros_like(Q)
    Q_post = np.zeros_like(Q)
    K_pre = np.zeros_like(K)
    K_post = np.zeros_like(K)

    # Complete capital & external-work accounting (P1.2)
    min_dF_stages = np.zeros(3, dtype=np.float64)
    min_dF_posture = 0.0
    F_man_start = manifold_free_capital(Q, K, g1, g2, walks[:, 0], walks[:, 1], 0.0, r, k_obs, maint_total)
    F_post_start = posture_free_capital(psi, c_prev, k_post, k_zero)
    total_man_auto_gain = np.zeros(n, dtype=np.float64)
    total_man_ext_work = np.zeros(n, dtype=np.float64)
    total_man_intervention_work = np.zeros(n, dtype=np.float64)
    total_post_auto_gain = np.zeros(n, dtype=np.float64)
    total_post_ext_work = np.zeros(n, dtype=np.float64)

    clr_active = mode in ("live", "ungated_clr", "frozen_q", "mean_matched_k", "scrambled_k", "restored_k")
    use_ungated_drive = mode == "ungated_clr"
    spins_active = mode != "frozen_q"

    def rhs_Q(Qi, Ki, u, v, ko_eff):
        if not spins_active:
            return np.zeros_like(Qi)
        sum_q = Qi.sum(axis=1, keepdims=True)
        M2 = np.swapaxes(Qi, 1, 2) @ Qi
        nem = Qi @ M2
        F = (Ki @ Qi) - g1 * sum_q - g2 * nem
        if np.any(ko_eff != 0.0):
            ke = np.asarray(ko_eff, dtype=np.float64)[:, None]
            F[ar, u] += ke * Qi[ar, v]
            F[ar, v] += ke * Qi[ar, u]
        return F - np.sum(F * Qi, axis=-1, keepdims=True) * Qi

    def rk4_step(Qi, Ki, u, v, ko, h, do_clr):
        kuv0 = Ki[ar, u, v].copy()
        ko_vec = np.full(n, ko, dtype=np.float64)

        def deriv(q, kuv_val):
            if do_clr:
                dq = rhs_Q(q, Ki, u, v, (kuv_val - kuv0) + ko)
                drive = float(ungated_drive) if use_ungated_drive else np.sum(q[ar, u] * q[ar, v], axis=-1)
                dk = eta_obs * (response_s3(kuv_val + ko) * drive - 2.0 * kuv_val / r)
                # Projected boundary at K = 0 acts as zero effective mobility when dk < 0
                dk = np.where((kuv_val <= 0.0) & (dk < 0.0), 0.0, dk)
                return dq, dk
            return rhs_Q(q, Ki, u, v, ko_vec), None

        dq1, dk1 = deriv(Qi, kuv0)
        q2 = _unit_sphere(Qi + 0.5 * h * dq1)
        k2 = np.maximum(kuv0 + 0.5 * h * dk1, 0.0) if do_clr else kuv0
        dq2, dk2 = deriv(q2, k2)
        q3 = _unit_sphere(Qi + 0.5 * h * dq2)
        k3 = np.maximum(kuv0 + 0.5 * h * dk2, 0.0) if do_clr else kuv0
        dq3, dk3 = deriv(q3, k3)
        q4 = _unit_sphere(Qi + h * dq3)
        k4 = np.maximum(kuv0 + h * dk3, 0.0) if do_clr else kuv0
        dq4, dk4 = deriv(q4, k4)
        Qn = _unit_sphere(Qi + (h / 6.0) * (dq1 + 2.0 * dq2 + 2.0 * dq3 + dq4))
        if do_clr:
            kn = np.maximum(kuv0 + (h / 6.0) * (dk1 + 2.0 * dk2 + 2.0 * dk3 + dk4), 0.0)
            Ki[ar, u, v] = kn
            Ki[ar, v, u] = kn
        return Qn

    tri_i, tri_j = np.triu_indices(N, 1)

    for t in range(horizon):
        u = walks[:, t]
        v = walks[:, t + 1]

        # 1. Commit prediction strictly BEFORE observing v
        qu = Q[ar, u]
        sim_u = np.einsum("bid,bd->bi", Q, qu)
        logits = (beta_read * np.sin(psi))[:, None] * sim_u
        logits[ar, u] = -1e9
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p[ar, u] = 0.0
        p /= p.sum(axis=1, keepdims=True)
        pred[:, t] = p
        posture_trace[:, t] = np.sin(psi)

        # 2. Living posture oscillator update with exact external-work handoff (RiverAscent.posture_external_work)
        sim_other = (sim_u.sum(axis=1) - 1.0) / (N - 1)
        c_obs = np.clip(np.sum(Q[ar, u] * Q[ar, v], axis=-1) - sim_other, -1.0, 1.0)
        w_post = k_post * (np.cos(psi - c_obs) - np.cos(psi - c_prev))
        total_post_ext_work += w_post
        Fp0 = posture_free_capital(psi, c_obs, k_post, k_zero)
        hp = 1.0 / Sp
        for _ in range(Sp):
            a1 = -k_post * np.sin(psi - c_obs) - k_zero * np.sin(psi)
            a2 = -k_post * np.sin(psi + 0.5 * hp * a1 - c_obs) - k_zero * np.sin(psi + 0.5 * hp * a1)
            a3 = -k_post * np.sin(psi + 0.5 * hp * a2 - c_obs) - k_zero * np.sin(psi + 0.5 * hp * a2)
            a4 = -k_post * np.sin(psi + hp * a3 - c_obs) - k_zero * np.sin(psi + hp * a3)
            psi = psi + (hp / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        Fp1 = posture_free_capital(psi, c_obs, k_post, k_zero)
        dFp = Fp1 - Fp0
        total_post_auto_gain += dFp
        min_dF_posture = min(min_dF_posture, float(dFp.min()))
        c_prev = c_obs

        # Record pre-stage1 encounter alignment and bond strength
        enc_c_pre_s1[:, t] = np.sum(Q[ar, u] * Q[ar, v], axis=-1)
        enc_k_before[:, t] = K[ar, u, v]

        # External work when sensory bridge k_obs turns ON at (u, v)
        total_man_ext_work += k_obs * enc_c_pre_s1[:, t]

        # 3. Stage 1: Sensory phase pull (fixed K, active k_obs)
        F0 = manifold_free_capital(Q, K, g1, g2, u, v, k_obs, r, k_obs, maint_total)
        h1 = dt_align / S
        for _ in range(S):
            Q = rk4_step(Q, K, u, v, k_obs, h1, False)
        F1 = manifold_free_capital(Q, K, g1, g2, u, v, k_obs, r, k_obs, maint_total)
        dF1 = F1 - F0
        total_man_auto_gain += dF1
        min_dF_stages[0] = min(min_dF_stages[0], float(dF1.min()))

        enc_c_pre_s2[:, t] = np.sum(Q[ar, u] * Q[ar, v], axis=-1)

        # 4. Stage 2: Joint spin + bond ascent (or ungated control update)
        if mode in ("hebbian", "ewma_hebbian"):
            F_before_h = manifold_free_capital(Q, K, g1, g2, u, v, k_obs, r, k_obs, maint_total)
            if mode == "hebbian":
                K[ar, u, v] = np.minimum(K[ar, u, v] + hebbian_delta, r / 2.0)
                K[ar, v, u] = K[ar, u, v]
                sync_maint_edge(u, v)
            else:
                K *= (1.0 - ewma_hebbian_alpha)
                K[ar, u, v] = np.minimum(K[ar, u, v] + ewma_hebbian_delta, r / 2.0)
                K[ar, v, u] = K[ar, u, v]
                sync_maint_full()
            F_after_h = manifold_free_capital(Q, K, g1, g2, u, v, k_obs, r, k_obs, maint_total)
            total_man_intervention_work += (F_after_h - F_before_h)

        F0 = manifold_free_capital(Q, K, g1, g2, u, v, k_obs, r, k_obs, maint_total)
        h2 = dt_clr / S
        for _ in range(S):
            Q = rk4_step(Q, K, u, v, k_obs, h2, clr_active)
        if clr_active:
            sync_maint_edge(u, v)
        F1 = manifold_free_capital(Q, K, g1, g2, u, v, k_obs, r, k_obs, maint_total)
        dF2 = F1 - F0
        total_man_auto_gain += dF2
        if clr_active and not use_ungated_drive:
            min_dF_stages[1] = min(min_dF_stages[1], float(dF2.min()))

        enc_k_after[:, t] = K[ar, u, v]

        # External work when sensory bridge k_obs turns OFF at (u, v)
        total_man_ext_work -= k_obs * np.sum(Q[ar, u] * Q[ar, v], axis=-1)

        # 5. Stage 3: Autonomous settling (k_obs = 0, fixed K)
        F0 = manifold_free_capital(Q, K, g1, g2, u, v, 0.0, r, k_obs, maint_total)
        h3 = dt_relax / S
        for _ in range(S):
            Q = rk4_step(Q, K, u, v, 0.0, h3, False)
        F1 = manifold_free_capital(Q, K, g1, g2, u, v, 0.0, r, k_obs, maint_total)
        dF3 = F1 - F0
        total_man_auto_gain += dF3
        min_dF_stages[2] = min(min_dF_stages[2], float(dF3.min()))

        # 6. Snapshots & pre-flood causal interventions AFTER completing transitions t=44 and t=84 (P0.2)
        if t == PRE_FLOOD_T:
            Q_pre = Q.copy()
            K_pre = K.copy()
            if mode in ("mean_matched_k", "scrambled_k", "restored_k"):
                F_pre_int = manifold_free_capital(Q, K, g1, g2, u, v, 0.0, r, k_obs, maint_total)
                if mode == "mean_matched_k":
                    means = K[:, tri_i, tri_j].mean(axis=1)
                    K.fill(0.0)
                    K[:, tri_i, tri_j] = means[:, None]
                    K[:, tri_j, tri_i] = means[:, None]
                else:
                    for i in range(n):
                        prng = np.random.default_rng([int(scramble_seed), int(ep_ids[i])])
                        p_idx = prng.permutation(len(tri_i))
                        vals = K[i, tri_i, tri_j].copy()
                        scr = vals[p_idx]
                        if mode == "restored_k":
                            scr = scr[np.argsort(p_idx)]
                        K[i, tri_i, tri_j] = scr
                        K[i, tri_j, tri_i] = scr
                sync_maint_full()
                F_post_int = manifold_free_capital(Q, K, g1, g2, u, v, 0.0, r, k_obs, maint_total)
                total_man_intervention_work += (F_post_int - F_pre_int)
        if t == POST_FLOOD_T:
            Q_post = Q.copy()
            K_post = K.copy()

    # Exact global capital conservation checks (P1.2), verified against fresh full-matrix F_man_end
    F_man_end = manifold_free_capital(Q, K, g1, g2, walks[:, -2], walks[:, -1], 0.0, r, k_obs, maint_total=None)
    F_post_end = posture_free_capital(psi, c_prev, k_post, k_zero)
    man_balance_err = float(np.max(np.abs(
        (F_man_end - F_man_start) - (total_man_auto_gain + total_man_ext_work + total_man_intervention_work)
    )))
    post_balance_err = float(np.max(np.abs(
        (F_post_end - F_post_start) - (total_post_auto_gain + total_post_ext_work)
    )))
    require(man_balance_err < 1e-10, f"Manifold capital conservation residual too large: {man_balance_err}")
    require(post_balance_err < 1e-12, f"Posture capital conservation residual too large: {post_balance_err}")
    require(np.isfinite(pred).all() and np.isfinite(Q).all() and np.isfinite(K).all(), "Nonfinite living state")
    require(K.min() >= 0.0 and np.allclose(K, np.swapaxes(K, 1, 2), atol=0.0), "Broken bond symmetry/nonnegativity")
    require(np.allclose(np.linalg.norm(Q, axis=-1), 1.0, atol=1e-12), "Broken unit sphere")

    return dict(
        pred=pred,
        posture=posture_trace,
        Q_pre=Q_pre,
        Q_post=Q_post,
        Q_end=Q,
        K_pre=K_pre,
        K_post=K_post,
        K_end=K,
        psi_end=psi,
        min_dF_stages=min_dF_stages,
        min_dF_posture=np.array(min_dF_posture, dtype=np.float64),
        total_man_auto_gain=total_man_auto_gain,
        total_man_ext_work=total_man_ext_work,
        total_man_intervention_work=total_man_intervention_work,
        total_post_auto_gain=total_post_auto_gain,
        total_post_ext_work=total_post_ext_work,
        man_balance_err=np.array(man_balance_err, dtype=np.float64),
        post_balance_err=np.array(post_balance_err, dtype=np.float64),
        enc_c_pre_s1=enc_c_pre_s1,
        enc_c_pre_s2=enc_c_pre_s2,
        enc_k_before=enc_k_before,
        enc_k_after=enc_k_after,
    )

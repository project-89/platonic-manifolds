"""M3D-20 Physics. Pauli-Screened Coherence Capital, Lateral-Inhibition Charge ODE & Living Pauli-CLR."""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.stats import spearmanr

from experiments.molecular_2d_geometry import representations

from .adapter import require
from .fullfield_physics import double_center_gram, merge_time_meshes
from .reciprocal_physics import (TIE_TOL, assign_by_marked_order, bessel_r0,
                                 clr_cost_primitive, clr_cost_slope,
                                 make_edge_marks)

CERT_TOL = 1e-12
MAX_BISECT = 8
AMP_INIT = 1.0
ETA_PAULI = 2.0
HORIZON_PAULI = 4.0
STEPS_PAULI = 32
REFINE_STEPS_PAULI = 64
QUANTILE_CRIT = 0.95
WHITEN_REL_TOL = 1e-10
SUBKERNEL_WEIGHTS = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float64)


@dataclass(frozen=True)
class PauliSupport:
    """Fixed undirected upper-triangle dense edge support with positive envelopes a_e = S_ij."""
    n: int
    i: np.ndarray
    j: np.ndarray
    env: np.ndarray
    w0_norm: float


def build_e7c_split_blocks(channels, tr, te):
    """Build exact reference-only PSD diagonal-1 S_tt, query S_qt, diag-0 S_diag0, and 4 PSD channels."""
    rows = np.r_[tr, te]
    n_tr = len(tr)
    idx_tt = np.ix_(tr, tr)
    idx_qt = np.ix_(te, tr)

    rbf_full = representations.rbf(channels["desc"][rows], n_tr)
    rbf_tt = 0.5 * (rbf_full[:n_tr] + rbf_full[:n_tr].T)
    np.fill_diagonal(rbf_tt, 1.0)
    rbf_qt = rbf_full[n_tr:].copy()

    t4_tt = 0.5 * (channels["fp4"][idx_tt] + channels["fp4"][idx_tt].T)
    t6_tt = 0.5 * (channels["fp6"][idx_tt] + channels["fp6"][idx_tt].T)
    mc_tt = 0.5 * (channels["maccs"][idx_tt] + channels["maccs"][idx_tt].T)
    np.fill_diagonal(t4_tt, 1.0)
    np.fill_diagonal(t6_tt, 1.0)
    np.fill_diagonal(mc_tt, 1.0)

    t4_qt = channels["fp4"][idx_qt].copy()
    t6_qt = channels["fp6"][idx_qt].copy()
    mc_qt = channels["maccs"][idx_qt].copy()

    s_raw = channels["e7c"][np.ix_(rows, tr)] + 0.10 * rbf_full
    require(np.isfinite(s_raw).all() and s_raw.min() >= 0.0, "Invalid dense E7c similarities")
    s_tt = 0.5 * (s_raw[:n_tr] + s_raw[:n_tr].T)
    np.fill_diagonal(s_tt, 1.0)
    s_qt = s_raw[n_tr:].copy()
    s_diag0 = s_raw.copy()
    np.fill_diagonal(s_diag0[:n_tr], 0.0)

    sub_tt = (t4_tt, t6_tt, mc_tt, rbf_tt)
    sub_qt = (t4_qt, t6_qt, mc_qt, rbf_qt)
    return s_tt, s_qt, s_diag0, sub_tt, sub_qt


def pauli_charge_solve(s_tt, s_qt, gamma=None, *, compute_diagnostics=True):
    """Zero-eigendecomposition Cholesky solve for Pauli-Screened induced charge U = G*(K), u_q = (K+gI)^{-1} k_q.

    When `compute_diagnostics=True`, a separate post-solve spectral audit logs eigenvalues and trace summaries;
    the solver itself uses strictly one float64 Cholesky factorization (`cho_factor`/`cho_solve`).
    """
    n = s_tt.shape[0]
    k_sym = 0.5 * (s_tt + s_tt.T)
    gam = float(np.trace(k_sym) / n) if gamma is None else float(gamma)
    require(gam > 1e-12 and np.isfinite(gam), f"Invalid screening scale gamma={gam}")

    # Pure Cholesky solve (zero eigendecomposition)
    m_mat = k_sym + gam * np.eye(n, dtype=np.float64)
    cf = cho_factor(m_mat, lower=True, check_finite=False)
    u_ref = cho_solve(cf, k_sym, check_finite=False).T
    u_ref = 0.5 * (u_ref + u_ref.T)
    u_q = cho_solve(cf, s_qt.T, check_finite=False).T

    # Check exact off-diagonal half-bound |G*_ij| < 1/2
    iu, ju = np.triu_indices(n, k=1)
    max_offdiag = float(np.max(np.abs(u_ref[iu, ju]))) if iu.size else 0.0
    require(max_offdiag < 0.5 + 1e-12, f"Pauli off-diagonal bound violated: {max_offdiag}")

    meta = dict(gamma=gam, max_abs_offdiag=max_offdiag)
    if compute_diagnostics:
        ev = eigh(k_sym, eigvals_only=True)
        lam_min = float(ev[0])
        lam_max = float(ev[-1])
        require(lam_min >= -1e-9, f"Expected PSD reference kernel for Cholesky charge solve, min_eig={lam_min}")
        ev_p = np.maximum(ev, 0.0)
        g_ev = ev_p / (ev_p + gam)
        meta.update(dict(
            lam_min=lam_min,
            lam_max=lam_max,
            lam_max_over_gamma=float(lam_max / gam),
            cond_raw=float(lam_max / max(lam_min, 1e-15)),
            cond_reg=float((lam_max + gam) / max(lam_min + gam, 1e-15)),
            tr_G_over_n=float(np.mean(g_ev)),
            tr_G2_over_n=float(np.mean(g_ev * g_ev)),
        ))
    return u_ref, u_q, meta


def verify_charge_ode(s_tt, s_qt, u_q_chol, gamma, n_check=8, t_horizon=25.0):
    """Verify continuous-time inhibitory oscillator ODE u_dot = -(K + gI) u + k_q converges to Cholesky u_q."""
    n = s_tt.shape[0]
    m_check = min(int(n_check), s_qt.shape[0])
    k_sym = 0.5 * (s_tt + s_tt.T)
    ev, q_mat = eigh(k_sym)
    ev_m = np.maximum(ev, 0.0) + float(gamma)
    kq_sub = s_qt[:m_check]  # (m_check, n)
    # Exact analytical ODE trajectory u(t) = (I - exp(-M t)) M^{-1} k_q starting from u(0) = 0
    # plus discrete explicit Euler stability check for monotone E_q decay!
    proj_k = kq_sub @ q_mat
    u_star = (proj_k / ev_m[None, :]) @ q_mat.T
    u_t = ((1.0 - np.exp(-ev_m * t_horizon))[None, :] * (proj_k / ev_m[None, :])) @ q_mat.T
    max_ode_err = float(np.max(np.abs(u_t - u_q_chol[:m_check])))
    max_star_err = float(np.max(np.abs(u_star - u_q_chol[:m_check])))

    # Also run explicit forward Euler with stable dt = 0.5 / lam_max(M) for 20 steps to verify monotone E_q descent
    m_mat = k_sym + float(gamma) * np.eye(n, dtype=np.float64)
    dt = 0.5 / float(ev_m[-1])
    u_cur = np.zeros_like(kq_sub)
    e_prev = np.zeros(m_check, dtype=np.float64)
    mono_euler = True
    for _ in range(20):
        grad = u_cur @ m_mat - kq_sub
        u_cur = u_cur - dt * grad
        e_cur = 0.5 * np.sum(u_cur * (u_cur @ m_mat), axis=1) - np.sum(kq_sub * u_cur, axis=1)
        if np.any(e_cur > e_prev + 1e-12):
            mono_euler = False
        e_prev = e_cur
    return dict(
        max_ode_chol_err=max_ode_err,
        max_spectral_chol_err=max_star_err,
        euler_energy_monotone=bool(mono_euler),
        t_horizon=float(t_horizon),
    )


def pauli_charge_centered_solve(s_tt, s_qt):
    """Double-centered Pauli-Screened charge solve with equipartition gamma_c = Tr(C_tt)/N."""
    n = s_tt.shape[0]
    c_tt, col_m, grand_m = double_center_gram(s_tt)
    c_qt = s_qt - s_qt.mean(axis=1, keepdims=True) - col_m + grand_m
    gam_c = float(np.trace(c_tt) / n)
    require(gam_c > 1e-12 and np.isfinite(gam_c), f"Degenerate centered trace scale {gam_c}")
    m_mat = c_tt + gam_c * np.eye(n, dtype=np.float64)
    cf = cho_factor(m_mat, lower=True, check_finite=False)
    u_ref = cho_solve(cf, c_tt, check_finite=False).T
    u_ref = 0.5 * (u_ref + u_ref.T)
    u_q = cho_solve(cf, c_qt.T, check_finite=False).T
    return u_ref, u_q, dict(gamma_c=gam_c)


def pauli_whitened_solve(k_tt, k_qt, gamma=None, tol_rel=WHITEN_REL_TOL):
    """Exact Pauli-Whitened coordinates Z_ref = Q sqrt(lam/(lam+g)), Z_q = k_q Q / sqrt(lam*(lam+g))."""
    n = k_tt.shape[0]
    k_sym = 0.5 * (k_tt + k_tt.T)
    gam = float(np.trace(k_sym) / n) if gamma is None else float(gamma)
    ev, q_mat = eigh(k_sym)
    ev = ev[::-1]
    q_mat = q_mat[:, ::-1]
    lam_max = float(ev[0])
    require(lam_max > 1e-12 and gam > 1e-12, "Degenerate kernel in pauli_whitened_solve")
    keep = ev > (tol_rel * lam_max)
    ev_k = ev[keep]
    q_k = q_mat[:, keep]
    z_ref = q_k * np.sqrt(ev_k / (ev_k + gam))[None, :]
    z_q = k_qt @ (q_k * (1.0 / np.sqrt(ev_k * (ev_k + gam)))[None, :])
    return z_ref, z_q, dict(gamma=gam, active_rank=int(np.sum(keep)), dropped_modes=int(np.sum(~keep)))


def pauli_whitened_centered_solve(s_tt, s_qt, tol_rel=WHITEN_REL_TOL):
    """Centered Pauli-Whitened coordinates explicitly dropping the centered null mode."""
    n = s_tt.shape[0]
    c_tt, col_m, grand_m = double_center_gram(s_tt)
    c_qt = s_qt - s_qt.mean(axis=1, keepdims=True) - col_m + grand_m
    gam_c = float(np.trace(c_tt) / n)
    return pauli_whitened_solve(c_tt, c_qt, gamma=gam_c, tol_rel=tol_rel)


def pauli_sparse_solve(s_diag0, n_tr):
    """Pauli-Screened charge on PSD-shifted historical sparse top-25 normalized graph K_sp = I + K_norm."""
    kt_sp, _, cross_sp = representations.blocks(s_diag0)
    k_sp_psd = np.eye(n_tr, dtype=np.float64) + 0.5 * (kt_sp + kt_sp.T)
    cross_sp_te = cross_sp[n_tr:]
    gam = float(np.trace(k_sp_psd) / n_tr)  # = 1.0 identically
    u_ref, u_q, meta = pauli_charge_solve(k_sp_psd, cross_sp_te, gamma=gam)
    return u_ref, u_q, meta


def extract_pauli_support(s_tt):
    """Extract positive off-diagonal undirected pairs and envelopes a_e = S_ij."""
    n = s_tt.shape[0]
    require(s_tt.shape == (n, n) and np.isfinite(s_tt).all() and s_tt.min() >= 0.0, "Invalid S_tt")
    iu, ju = np.triu_indices(n, k=1)
    vals = 0.5 * (s_tt[iu, ju] + s_tt[ju, iu])
    mask = vals > 0.0
    env = vals[mask].copy()
    w0_norm = float(np.linalg.norm(env * AMP_INIT))
    return PauliSupport(n=n, i=iu[mask], j=ju[mask], env=env, w0_norm=w0_norm)


def fill_pauli_coupling(buf, sup, w_vec):
    """Populate symmetric (N, N) coupling matrix K with fixed diagonal 1.0 and off-diagonals w_e."""
    buf.fill(0.0)
    if sup.i.size:
        buf[sup.i, sup.j] = w_vec
        buf[sup.j, sup.i] = w_vec
    np.fill_diagonal(buf, 1.0)
    return buf


def pauli_wiener_spectral(k_mat, gamma):
    """Exact spectral Pauli-Screened equilibrium G*(K) = K_+(K_+ + gI)^{-1}, envelope Phi*(K), and B = (K_+ + gI)^{-1}."""
    k_sym = 0.5 * (k_mat + k_mat.T)
    ev, q_mat = eigh(k_sym)
    ev_p = np.maximum(ev, 0.0)
    ev_neg = np.minimum(ev, 0.0)
    g_ev = ev_p / (ev_p + gamma)
    inv_ev = 1.0 / (ev_p + gamma)
    g_star = (q_mat * g_ev[None, :]) @ q_mat.T
    g_star = 0.5 * (g_star + g_star.T)
    b_inv = (q_mat * inv_ev[None, :]) @ q_mat.T
    b_inv = 0.5 * (b_inv + b_inv.T)
    phi_star = float(np.sum(ev_p - gamma * np.log1p(ev_p / gamma)))
    neg_mass = float(np.sum(-ev_neg))
    k_frob = float(np.linalg.norm(ev))
    neg_frob = float(np.linalg.norm(ev_neg))
    pos_proj_disp = float(neg_frob / max(k_frob, 1e-30))
    return dict(
        G=g_star,
        B=b_inv,
        phi_star=phi_star,
        min_eig=float(ev[0]),
        n_neg_eigs=int(np.sum(ev < -1e-9)),
        neg_spec_mass=neg_mass,
        pos_proj_disp=pos_proj_disp,
    )


def pauli_critical_r(g0_mat, sup, x0=AMP_INIT, q_pct=QUANTILE_CRIT):
    """Outcome-independent finite-amplitude critical scale r = 2 x_0 / (R_0(x_0) * Q_95(G*_{0,ij} > 0))."""
    c0 = g0_mat[sup.i, sup.j]
    pos_c = c0[c0 > 0.0]
    require(pos_c.size > 0, "No positive off-diagonal screened alignments for critical r")
    q_val = float(np.quantile(pos_c, q_pct))
    require(q_val > 1e-12 and np.isfinite(q_val), f"Degenerate critical alignment quantile {q_val}")
    r0_x0 = float(bessel_r0(np.array([x0], dtype=np.float64))[0])
    r_val = float((2.0 * x0) / (r0_x0 * q_val))
    n_super = int(np.sum(c0 > q_val))
    return r_val, q_val, n_super


def _assign_by_tie_avg_fast(multiset_sorted, scores, marks):
    """Vectorized tie-averaged assignment matching exact sorted-order tie groups."""
    order = np.lexsort((marks, scores))
    s_ord = scores[order]
    out = np.empty_like(multiset_sorted)
    n = len(s_ord)
    if n == 0:
        return out, 0.0
    breaks = np.flatnonzero(np.abs(np.diff(s_ord)) > TIE_TOL) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))
    lengths = ends - starts
    max_sq_disc = 0.0
    if np.all(lengths == 1):
        out[order] = multiset_sorted
        return out, 0.0
    csum = np.concatenate(([0.0], np.cumsum(multiset_sorted)))
    means = (csum[ends] - csum[starts]) / lengths
    assigned = np.repeat(means, lengths)
    out[order] = assigned
    tie_groups = np.flatnonzero(lengths > 1)
    if tie_groups.size:
        diffs = multiset_sorted - assigned
        max_sq_disc = float(np.max(np.abs(diffs)))
    return out, max_sq_disc


def evolve_pauli_clr(
    sup,
    k0_mat,
    gamma,
    r_clr,
    mode="live",
    steps=STEPS_PAULI,
    horizon=HORIZON_PAULI,
    eta=ETA_PAULI,
    dt_mesh=None,
    track_shadow=False,
):
    """Integrate Living Pauli-CLR via certified midpoint steps using zero-quadrature convexity lower bound."""
    n = sup.n
    x = np.full(sup.env.shape, AMP_INIT, dtype=np.float64)
    x_shad = x.copy() if track_shadow else None
    k_buf = np.zeros((n, n), dtype=np.float64)

    init_spec = pauli_wiener_spectral(k0_mat, gamma)
    g0 = init_spec["G"]
    c0 = g0[sup.i, sup.j].copy()
    maint_0 = float(np.sum(sup.env * clr_cost_primitive(x, r_clr))) if sup.i.size else 0.0
    f_0 = 0.5 * init_spec["phi_star"] - maint_0

    if mode == "frozen":
        return dict(
            mode="frozen",
            x=x.copy(),
            w=sup.env * x,
            spec=init_spec,
            mesh=[horizon / steps] * steps if dt_mesh is None else list(dt_mesh),
            F_init=f_0,
            F_final=f_0,
            dF_total=0.0,
            min_D_lower=0.0,
            certified=True,
            n_bisections=0,
            x_min=float(x.min()) if x.size else 1.0,
            x_max=float(x.max()) if x.size else 1.0,
            x_floor=float(AMP_INIT * np.exp(-eta * (0.25 + 2.0 / r_clr) * horizon)),
        )

    require(mode in ("live", "shadow"), f"Unknown Pauli-CLR mode: {mode}")
    queue = list(dt_mesh) if dt_mesh is not None else [horizon / float(steps)] * int(steps)
    mesh_used = []
    min_d_lower = float("inf")
    certified = True
    n_bisections = 0

    cur_spec = init_spec
    while queue:
        dt = float(queue.pop(0))
        c_cur = cur_spec["G"][sup.i, sup.j] if mode == "live" else c0
        accepted = False
        for attempt in range(MAX_BISECT + 1):
            dx1 = eta * (bessel_r0(x) * c_cur - 2.0 * x / r_clr)
            x_mid = x + 0.5 * dt * dx1
            if np.all(x_mid > 1e-12):
                if mode == "live":
                    fill_pauli_coupling(k_buf, sup, sup.env * x_mid)
                    mid_spec = pauli_wiener_spectral(k_buf, gamma)
                    c_mid = mid_spec["G"][sup.i, sup.j]
                else:
                    c_mid = c0
                dx_mid = eta * (bessel_r0(x_mid) * c_mid - 2.0 * x_mid / r_clr)
                x_next = x + dt * dx_mid
                if np.all(x_next > 1e-12) and np.isfinite(x_next).all():
                    if mode == "live":
                        slope_next = clr_cost_slope(x_next, r_clr)
                        d_lower = float(np.sum(sup.env * (c_cur - slope_next) * (x_next - x)))
                        if d_lower >= -CERT_TOL:
                            fill_pauli_coupling(k_buf, sup, sup.env * x_next)
                            next_spec = pauli_wiener_spectral(k_buf, gamma)
                            x = x_next
                            cur_spec = next_spec
                            min_d_lower = min(min_d_lower, d_lower)
                            mesh_used.append(dt)
                            accepted = True
                            break
                    else:
                        x = x_next
                        mesh_used.append(dt)
                        accepted = True
                        break
            if dt_mesh is not None or attempt == MAX_BISECT:
                certified = False
                break
            dt *= 0.5
            queue.insert(0, dt)
            n_bisections += 1
        if not accepted:
            certified = False
            break
        if track_shadow and mode == "live":
            ds1 = eta * (bessel_r0(x_shad) * c0 - 2.0 * x_shad / r_clr)
            xs_mid = np.maximum(x_shad + 0.5 * dt * ds1, 1e-12)
            ds_mid = eta * (bessel_r0(xs_mid) * c0 - 2.0 * xs_mid / r_clr)
            x_shad = np.maximum(x_shad + dt * ds_mid, 1e-12)

    if mode == "shadow":
        fill_pauli_coupling(k_buf, sup, sup.env * x)
        cur_spec = pauli_wiener_spectral(k_buf, gamma)
        min_d_lower = 0.0

    maint_t = float(np.sum(sup.env * clr_cost_primitive(x, r_clr))) if sup.i.size else 0.0
    f_t = 0.5 * cur_spec["phi_star"] - maint_t
    x_floor = float(AMP_INIT * np.exp(-eta * (0.25 + 2.0 / r_clr) * horizon))
    if mode == "live":
        if f_t < f_0 - CERT_TOL:
            certified = False
        if x.size and float(x.min()) < x_floor * (1.0 - 1e-6):
            certified = False

    return dict(
        mode=mode,
        x=x.copy(),
        w=sup.env * x,
        x_shadow=None if x_shad is None else x_shad.copy(),
        w_shadow=None if x_shad is None else (sup.env * x_shad),
        spec=cur_spec,
        mesh=mesh_used,
        F_init=f_0,
        F_final=f_t,
        dF_total=float(f_t - f_0),
        min_D_lower=0.0 if min_d_lower == float("inf") else float(min_d_lower),
        certified=bool(certified),
        n_bisections=int(n_bisections),
        x_min=float(x.min()) if x.size else 1.0,
        x_max=float(x.max()) if x.size else 1.0,
        x_floor=x_floor,
    )


def build_pauli_living_and_controls(s_tt, s_qt, seed, is_pilot=False):
    """Run Living Pauli-CLR and all 5 synchronized causal controls under the locked fixed-drive probe."""
    n = s_tt.shape[0]
    k0 = 0.5 * (s_tt + s_tt.T)
    gam = float(np.trace(k0) / n)
    sup = extract_pauli_support(k0)
    init_spec = pauli_wiener_spectral(k0, gam)
    r_clr, q95, n_super = pauli_critical_r(init_spec["G"], sup)

    live = evolve_pauli_clr(sup, k0, gam, r_clr, mode="live", track_shadow=True)
    require(live["certified"], "Living Pauli-CLR failed certification")
    # Synchronized shadow trajectory on the exact live mesh
    shadow = evolve_pauli_clr(sup, k0, gam, r_clr, mode="shadow", dt_mesh=live["mesh"])
    require(shadow["certified"], "Shadow Pauli-CLR failed certification")
    frozen = evolve_pauli_clr(sup, k0, gam, r_clr, mode="frozen", dt_mesh=live["mesh"])

    # Construct terminal coupling matrices for the 3 matched-norm / matched-multiset controls
    w_live = live["w"]
    w0 = sup.env * AMP_INIT
    w_shad = shadow["w"]
    gain_ratio = float(np.linalg.norm(w_live) / max(sup.w0_norm, 1e-30))
    w_gain = w0 * gain_ratio

    sorted_w_live = np.sort(w_live)
    marks_r0 = make_edge_marks(len(w0), int(seed), 701)
    marks_fr = make_edge_marks(len(w0), int(seed), 702)
    w_rank0 = assign_by_marked_order(sorted_w_live, w0, marks_r0)
    w_frozrank = assign_by_marked_order(sorted_w_live, w_shad, marks_fr)
    w_tieavg, tieavg_disc = _assign_by_tie_avg_fast(sorted_w_live, w_shad, marks_fr)

    buf = np.zeros((n, n), dtype=np.float64)

    def probe_from_spec(spec):
        b_mat = spec["B"]
        # Row i of u_ref is (B_T k_i^0)^T = (k_i^0)^T B_T, matching row q of u_q = (k_q^0)^T B_T identically!
        u_ref = k0 @ b_mat
        u_q = s_qt @ b_mat
        return u_ref, u_q

    def spec_from_w(w_vec):
        fill_pauli_coupling(buf, sup, w_vec)
        return pauli_wiener_spectral(buf, gam)

    spec_gain = spec_from_w(w_gain)
    spec_rank0 = spec_from_w(w_rank0)
    spec_frozrank = spec_from_w(w_frozrank)
    spec_tieavg = spec_from_w(w_tieavg)

    probes = {
        "pauli_live_clr": probe_from_spec(live["spec"]),
        "pauli_frozen": probe_from_spec(frozen["spec"]),
        "pauli_shadow_clr": probe_from_spec(shadow["spec"]),
        "pauli_gain_ctrl": probe_from_spec(spec_gain),
        "pauli_rank0_ctrl": probe_from_spec(spec_rank0),
        "pauli_frozrank_ctrl": probe_from_spec(spec_frozrank),
        "pauli_frozrank_tieavg": probe_from_spec(spec_tieavg),
    }

    # Diagnostics
    g0_gram = probes["pauli_frozen"][0] @ probes["pauli_frozen"][0].T
    gT_gram = probes["pauli_live_clr"][0] @ probes["pauli_live_clr"][0].T
    probe_gram_disp = float(np.linalg.norm(gT_gram - g0_gram) / max(np.linalg.norm(g0_gram), 1e-30))
    post_gain_disp = float(np.linalg.norm(w_live - w_gain) / max(np.linalg.norm(w_live), 1e-30))
    rho_w_init = float(spearmanr(w0, w_live).statistic) if w0.size > 2 else 1.0
    rho_w_shad = float(spearmanr(w_shad, w_live).statistic) if w0.size > 2 else 1.0
    rho_x_shad = float(spearmanr(shadow["x"], live["x"]).statistic) if w0.size > 2 else 1.0

    pilot_refine = None
    if is_pilot:
        ref_run = evolve_pauli_clr(sup, k0, gam, r_clr, mode="live", steps=REFINE_STEPS_PAULI)
        require(ref_run["certified"], "Pilot 64-step Pauli-CLR refinement failed certification")
        k32 = fill_pauli_coupling(np.zeros((n, n)), sup, live["w"])
        k64 = fill_pauli_coupling(np.zeros((n, n)), sup, ref_run["w"])
        pilot_refine = dict(
            dx_32v64=float(np.max(np.abs(live["x"] - ref_run["x"]))),
            dK_32v64=float(np.max(np.abs(k32 - k64))),
            dG_32v64=float(np.max(np.abs(live["spec"]["G"] - ref_run["spec"]["G"]))),
            dF_32v64=float(abs(live["F_final"] - ref_run["F_final"])),
            ref_min_D_lower=float(ref_run["min_D_lower"]),
            ref_bisections=int(ref_run["n_bisections"]),
        )

    diag = dict(
        gamma=gam,
        r_clr=r_clr,
        q95_G0_pos=q95,
        n_edges=int(sup.i.size),
        n_supercritical_init=n_super,
        certified=bool(live["certified"]),
        n_bisections=int(live["n_bisections"]),
        F_init=float(live["F_init"]),
        F_final=float(live["F_final"]),
        dF_total=float(live["dF_total"]),
        min_D_lower=float(live["min_D_lower"]),
        x_min=float(live["x_min"]),
        x_max=float(live["x_max"]),
        x_floor=float(live["x_floor"]),
        gain_ratio=gain_ratio,
        post_gain_bond_disp=post_gain_disp,
        rho_w_init=rho_w_init,
        rho_w_shadow=rho_w_shad,
        rho_x_shadow=rho_x_shad,
        live_min_eig=float(live["spec"]["min_eig"]),
        live_n_neg_eigs=int(live["spec"]["n_neg_eigs"]),
        live_neg_spec_mass=float(live["spec"]["neg_spec_mass"]),
        live_pos_proj_disp=float(live["spec"]["pos_proj_disp"]),
        probe_gram_disp=probe_gram_disp,
        tieavg_max_disc=float(tieavg_disc),
        pilot_refine=pilot_refine,
    )
    return probes, diag


def evolve_pauli_subkernel_clr(sub_tt, sub_qt, gamma=1.0, steps=32, horizon=4.0, eta=0.5):
    """Exploratory PSD-preserving living CLR over the 4 PSD E7c sub-kernels K(x) = sum_l a_l x_l B_l."""
    a = SUBKERNEL_WEIGHTS.copy()
    x = np.ones(4, dtype=np.float64)

    def combine(xv, mats):
        out = np.zeros_like(mats[0])
        for al, xl, bl in zip(a, xv, mats):
            out += (al * xl) * bl
        return out

    k0 = combine(x, sub_tt)
    g0 = pauli_wiener_spectral(k0, gamma)["G"]
    c0 = np.array([0.5 * float(np.sum(g0 * b)) / b.shape[0] for b in sub_tt], dtype=np.float64)
    # Set r_sub at median initial drive so channels actively differentiate around equilibrium
    r0_1 = float(bessel_r0(np.array([1.0]))[0])
    r_sub = float(2.0 / (r0_1 * max(float(np.median(c0)), 1e-6)))
    n = sub_tt[0].shape[0]

    def eval_phi_and_c(xv):
        km = combine(xv, sub_tt)
        sp = pauli_wiener_spectral(km, gamma)
        c_vec = np.array([0.5 * float(np.sum(sp["G"] * b)) / n for b in sub_tt], dtype=np.float64)
        return sp, c_vec

    sp0, _ = eval_phi_and_c(x)
    f_0 = (0.5 / n) * sp0["phi_star"] - float(np.sum(a * clr_cost_primitive(x, r_sub)))
    dt = horizon / float(steps)
    min_d_lower = float("inf")
    cur_sp, cur_c = sp0, c0
    for _ in range(steps):
        dx1 = eta * (bessel_r0(x) * cur_c - 2.0 * x / r_sub)
        x_mid = np.maximum(x + 0.5 * dt * dx1, 1e-12)
        _, mid_c = eval_phi_and_c(x_mid)
        dx_mid = eta * (bessel_r0(x_mid) * mid_c - 2.0 * x_mid / r_sub)
        x_next = np.maximum(x + dt * dx_mid, 1e-12)
        d_lo = float(np.sum(a * (cur_c - clr_cost_slope(x_next, r_sub)) * (x_next - x)))
        min_d_lower = min(min_d_lower, d_lo)
        x = x_next
        cur_sp, cur_c = eval_phi_and_c(x)

    f_t = (0.5 / n) * cur_sp["phi_star"] - float(np.sum(a * clr_cost_primitive(x, r_sub)))
    # Fixed-original-drive probe: apply evolved PSD inverse B_T = (K_T + gamma I)^{-1} to original (k0, kq0)
    kq0 = combine(np.ones(4, dtype=np.float64), sub_qt)
    b_t = cur_sp["B"]
    u_ref = k0 @ b_t
    u_q = kq0 @ b_t
    diag = dict(
        x_final=x.tolist(),
        r_sub=r_sub,
        eta=float(eta),
        F_init=float(f_0),
        F_final=float(f_t),
        dF_total=float(f_t - f_0),
        min_D_lower=float(min_d_lower),
        min_eig_Kt=float(cur_sp["min_eig"]),
        certified=bool(min_d_lower >= -CERT_TOL and f_t >= f_0 - CERT_TOL and cur_sp["min_eig"] >= -1e-9),
    )
    return (u_ref, u_q), diag

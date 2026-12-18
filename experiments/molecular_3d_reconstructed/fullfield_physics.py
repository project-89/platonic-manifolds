"""M3D-19 Physics. Centered full-field living coupled-oscillator lattice & exact inductive insertion."""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from scipy.special import i0e, i1e

from zero_nn.coherence_capital import (CoherenceCapitalBath,
                                       insert_online_coherence_capital as insert,
                                       solve_coherence_capital_lohe)

from .adapter import require
from .reciprocal_physics import (AMP_INIT, CERT_TOL, ETA, HORIZON, MAX_BISECT,
                                 MU_U, R_CLR, REFINE_STEPS, STEPS, TIE_TOL,
                                 assign_by_marked_order, bessel_r0,
                                 clr_cost_primitive, clr_cost_slope,
                                 make_edge_marks)

D_BATH = 256
INIT_STEPS = 400
MU = MU_U
EXP_POS_FLOOR = float(AMP_INIT * np.exp(-ETA * (0.5 + 2.0 / R_CLR) * HORIZON))


@dataclass(frozen=True)
class DenseSupport:
    """Fixed undirected upper-triangle dense edge support with positive envelopes a_e = S_e / (2s)."""
    n: int
    i: np.ndarray
    j: np.ndarray
    env: np.ndarray
    inv_scale: float
    w0_norm: float


def _row_norm(u):
    norms = np.linalg.norm(u, axis=1, keepdims=True)
    require(np.all(norms > 1e-12) and np.isfinite(norms).all(), "Degenerate oscillator norm")
    return u / norms


def center_rows(u):
    """Exact row centering V = H U."""
    return u - u.mean(axis=0, keepdims=True)


def double_center_gram(s_tt):
    """Double-center symmetric reference Gram C = H S H."""
    s_sym = 0.5 * (s_tt + s_tt.T)
    col_mean = s_sym.mean(axis=0, keepdims=True)
    grand_mean = float(s_sym.mean())
    c = s_sym - col_mean - col_mean.T + grand_mean
    c = 0.5 * (c + c.T)
    return c, col_mean, grand_mean


def spectral_scale(c_tt):
    """Exact spectral norm / top eigenvalue s = ||H S H||_op for symmetric centered Gram."""
    evals = eigh(c_tt, eigvals_only=True)
    lam_max = float(evals[-1])
    require(lam_max > 1e-12 and np.isfinite(lam_max), f"Degenerate centered Gram spectral scale: {lam_max}")
    return lam_max, evals


def extract_dense_support(s_tt, scale):
    """Extract positive off-diagonal undirected pairs and envelopes a_e = S_{ij} / (2s)."""
    n = s_tt.shape[0]
    require(s_tt.shape == (n, n) and np.isfinite(s_tt).all() and s_tt.min() >= 0.0, "Invalid dense S_tt")
    require(scale > 1e-12 and np.isfinite(scale), "Invalid spectral scale")
    iu, ju = np.triu_indices(n, k=1)
    vals = 0.5 * (s_tt[iu, ju] + s_tt[ju, iu])
    mask = vals > 0.0
    env = vals[mask] / (2.0 * scale)
    w0 = env * AMP_INIT
    w0_norm = float(np.linalg.norm(w0))
    return DenseSupport(n=n, i=iu[mask], j=ju[mask], env=env, inv_scale=1.0 / scale, w0_norm=w0_norm)


def fill_dense_symmetric(buf, sup, w_vec):
    """Populate symmetric (N, N) coupling matrix W with fixed diagonal 1/s and off-diagonals w_e."""
    buf.fill(0.0)
    if sup.i.size:
        buf[sup.i, sup.j] = w_vec
        buf[sup.j, sup.i] = w_vec
    np.fill_diagonal(buf, sup.inv_scale)
    return buf


def dense_initial_crowding(c_tt, scale, u0):
    """Frozen uncentered crowding lambda = <HSH/s, U_0 U_0^T> / ||U_0^T U_0||_F^2."""
    c_scaled = c_tt / scale
    i_phi = float(np.sum((c_scaled @ u0) * u0))
    cov = u0.T @ u0
    frob_sq = float(np.sum(cov * cov))
    require(i_phi > 0.0 and frob_sq > 0.0 and np.isfinite(i_phi), "Degenerate dense initial crowding")
    return i_phi / frob_sq, i_phi


def solve_dense_equilibrium(s_tt, seed, dim=D_BATH, steps=INIT_STEPS, center_k=True):
    """Solve centered diagonal-1 dense Coherence Capital equilibrium U_0 on (S^{D-1})^N."""
    n = s_tt.shape[0]
    c_tt, col_mean, grand_mean = double_center_gram(s_tt)
    scale, evals = spectral_scale(c_tt)
    init = np.random.default_rng(int(seed)).standard_normal((n, dim))
    _, bath = solve_coherence_capital_lohe(
        s_tt / scale, dim=dim, p=0.5, steps=steps, seed=int(seed), Z_init=init, center_K=center_k
    )
    require(bath.monotone_legal, "Dense equilibrium failed CapitalLegal monotonicity")
    u0 = bath.Z_anchors.copy()
    lam, i_phi = dense_initial_crowding(c_tt, scale, u0)
    v0 = center_rows(u0)
    cov_v = v0.T @ v0
    pr_cent = float((np.sum(v0 * v0) ** 2) / max(float(np.sum(cov_v * cov_v)), 1e-30))
    u_mean_sq = float(np.sum(u0.mean(axis=0) ** 2))
    pos_evals = evals[evals > 1e-9]
    neg_evals = evals[evals < -1e-9]
    pos_pr = float((np.sum(pos_evals) ** 2) / max(float(np.sum(pos_evals ** 2)), 1e-30))
    meta = dict(
        scale=scale,
        lam=lam,
        i_phi=i_phi,
        pr_raw=float(bath.pr),
        pr_centered=pr_cent,
        u_mean_sq=u_mean_sq,
        converged=bool(bath.converged),
        stop_reason=str(bath.stop_reason),
        final_rel_grad=float(bath.final_rel_grad),
        n_pos_evals=int(len(pos_evals)),
        n_neg_evals=int(len(neg_evals)),
        pos_spec_pr=pos_pr,
        lead_sq_share=float((evals[-1] ** 2) / max(float(np.sum(evals ** 2)), 1e-30)),
    )
    return u0, c_tt, col_mean, grand_mean, scale, lam, i_phi, meta


def center_dense_cross(s_tt, s_qt, c_tt, col_mean, grand_mean, scale):
    """Exact inductive query centering and leave-one-out self-excluded reference centering."""
    n = s_tt.shape[0]
    require(n >= 2, "Leave-one-out centering requires N >= 2")
    # Held-out queries: k_q = (s_q - mean(s_q) - col_mean + grand_mean) / scale
    k_te = (s_qt - s_qt.mean(axis=1, keepdims=True) - col_mean + grand_mean) / scale
    # Leave-one-out self-excluded references: k_LOO(i, j) = (N / (s(N-1))) * (C_{ij} + C_{ii} / (N-1)), j != i
    diag_c = np.diag(c_tt)
    k_tr = (float(n) / (scale * float(n - 1))) * (c_tt + diag_c[:, None] / float(n - 1))
    np.fill_diagonal(k_tr, 0.0)
    require(np.isfinite(k_tr).all() and np.isfinite(k_te).all(), "Nonfinite centered cross-kernels")
    require(float(np.max(np.abs(k_te.sum(axis=1)))) < 1e-10, "Query centered cross-kernel failed zero-sum")
    require(float(np.max(np.abs(k_tr.sum(axis=1)))) < 1e-10, "LOO reference cross-kernel failed zero-sum")
    return k_tr, k_te


def insert_dense_into_bath(k_tr, k_te, u_anchors, lam, i_phi_0):
    """Insert pre-centered cross-kernels into immutable bath with center_K=False (zero drift)."""
    n, dim = u_anchors.shape
    c_cov = u_anchors.T @ u_anchors
    frob_sq = float(np.sum(c_cov * c_cov))
    pr = float((n * n) / max(frob_sq, 1e-30))
    bath = CoherenceCapitalBath(
        Z_anchors=u_anchors.copy(),
        C_cov=c_cov,
        gamma_self=float(n * lam),
        I_phi=float(i_phi_0),
        pr=pr,
        capital_value=float(i_phi_0 * np.sqrt(pr)),
        p=0.5,
        capital_history=(float(i_phi_0 * np.sqrt(pr)),),
        n_accepted_steps=0,
        n_rejected_steps=0,
        monotone_legal=True,
        center_K=False,
    )
    return insert(k_tr, bath), insert(k_te, bath)


def full_degree_blocks(s_tt, s_qt):
    """Diagonal-zero unpruned degree-normalized dense blocks (clean top-25-removal comparator)."""
    n = s_tt.shape[0]
    s_tr = 0.5 * (s_tt + s_tt.T)
    np.fill_diagonal(s_tr, 0.0)
    require(np.all(s_tr >= 0.0) and np.all(s_qt >= 0.0), "Negative similarity in full_degree_blocks")
    deg_tr = s_tr.sum(axis=1)
    deg_te = s_qt.sum(axis=1)
    require(np.all(deg_tr > 1e-12) and np.all(deg_te > 1e-12), "Isolated node in full_degree_blocks")
    inv_tr = 1.0 / np.sqrt(deg_tr)
    kt = (s_tr * inv_tr[:, None]) * inv_tr[None, :]
    kt = 0.5 * (kt + kt.T)
    cross_tr = kt.copy()
    cross_te = (s_qt * (1.0 / np.sqrt(deg_te))[:, None]) * inv_tr[None, :]
    return kt, cross_tr, cross_te


def _non_maint_energy(sup, lam, u, w_vec):
    v = center_rows(u)
    gc = v @ v.T
    diag_term = 0.5 * sup.inv_scale * float(np.sum(v * v))
    off_term = float(np.sum(w_vec * gc[sup.i, sup.j])) if sup.i.size else 0.0
    cu = u.T @ u
    crowd_term = 0.25 * lam * float(np.sum(cu * cu))
    return diag_term + off_term - crowd_term


def _free_capital_components(sup, lam, u, x, r=R_CLR):
    w_vec = sup.env * x
    b_val = _non_maint_energy(sup, lam, u, w_vec)
    maint = float(np.sum(sup.env * clr_cost_primitive(x, r))) if sup.i.size else 0.0
    return dict(B=b_val, maint=maint, F=b_val - maint)


def _oscillator_drift(w_buf, sup, lam, mu, u, w_vec):
    v = center_rows(u)
    fill_dense_symmetric(w_buf, sup, w_vec)
    wv = w_buf @ v
    force_cent = wv - wv.mean(axis=0, keepdims=True)
    force = force_cent - lam * (u @ (u.T @ u))
    proj = force - np.sum(force * u, axis=1, keepdims=True) * u
    return mu * proj, v


def evolve_full_field(
    sup,
    u0,
    lam,
    mode="live",
    steps=STEPS,
    horizon=HORIZON,
    r_clr=R_CLR,
    eta=ETA,
    mu=MU,
    dt_mesh=None,
    k_schedule=None,
    record_schedule=False,
    track_shadow=False,
):
    """Integrate the dense centered-alignment coupled system via projected midpoint steps."""
    n = sup.n
    u = _row_norm(np.asarray(u0, dtype=np.float64))
    x = np.full(sup.env.shape, AMP_INIT, dtype=np.float64)
    x_shad = x.copy() if track_shadow else None

    if mode == "live":
        live_x, certify, prescribed = True, True, False
    elif mode == "frozen":
        live_x, certify, prescribed = False, True, False
    elif mode == "prescribed":
        require(k_schedule is not None, "prescribed mode requires k_schedule")
        live_x, certify, prescribed = False, False, True
    else:
        raise ValueError(f"Unknown dense evolution mode: {mode}")

    w_buf = np.zeros((n, n), dtype=np.float64)

    if prescribed:
        intervals = [(float(seg[0]), seg[1], seg[2], seg[3]) for seg in k_schedule]
    elif dt_mesh is not None:
        intervals = [(float(dt), None, None, None) for dt in dt_mesh]
    else:
        dt0 = float(horizon) / int(steps)
        intervals = [(dt0, None, None, None) for _ in range(int(steps))]

    def step_once(u_c, x_c, xs_c, dt, w_trip=None):
        if prescribed:
            w0, wm, w1 = w_trip
            du0, _ = _oscillator_drift(w_buf, sup, lam, mu, u_c, w0)
            u_m = _row_norm(u_c + 0.5 * dt * du0)
            dum, _ = _oscillator_drift(w_buf, sup, lam, mu, u_m, wm)
            u_n = _row_norm(u_c + dt * dum)
            return u_n, x_c, xs_c, (w0, wm, w1), None

        w0 = sup.env * x_c
        du0, v0 = _oscillator_drift(w_buf, sup, lam, mu, u_c, w0)
        c0 = (v0 @ v0.T)[sup.i, sup.j]
        if live_x:
            dx0 = eta * (c0 * bessel_r0(x_c) - 2.0 * x_c / r_clr)
            x_m = x_c + 0.5 * dt * dx0
            if not (np.isfinite(x_m).all() and np.all(x_m > 0.0)):
                return None
        else:
            x_m = x_c

        if xs_c is not None:
            dxs0 = eta * (c0 * bessel_r0(xs_c) - 2.0 * xs_c / r_clr)
            xs_m = xs_c + 0.5 * dt * dxs0
            if not (np.isfinite(xs_m).all() and np.all(xs_m > 0.0)):
                return None
        else:
            xs_m = None

        u_m = _row_norm(u_c + 0.5 * dt * du0)
        wm = sup.env * x_m
        dum, vm = _oscillator_drift(w_buf, sup, lam, mu, u_m, wm)
        cm = (vm @ vm.T)[sup.i, sup.j]

        if live_x:
            dxm = eta * (cm * bessel_r0(x_m) - 2.0 * x_m / r_clr)
            x_n = x_c + dt * dxm
            if not (np.isfinite(x_n).all() and np.all(x_n > 0.0)):
                return None
        else:
            x_n = x_c

        if xs_c is not None:
            dxsm = eta * (cm * bessel_r0(xs_m) - 2.0 * xs_m / r_clr)
            xs_n = xs_c + dt * dxsm
            if not (np.isfinite(xs_n).all() and np.all(xs_n > 0.0)):
                return None
        else:
            xs_n = None

        u_n = _row_norm(u_c + dt * dum)
        w1 = sup.env * x_n
        xs_trip = (sup.env * xs_c, sup.env * xs_m, sup.env * xs_n) if xs_c is not None else None
        return u_n, x_n, xs_n, (w0, wm, w1), xs_trip

    comp0_maint_scalar = float(clr_cost_primitive(np.array([AMP_INIT], dtype=np.float64), r_clr)[0])
    b0 = _non_maint_energy(sup, lam, u, intervals[0][1] if prescribed else (sup.env * x))
    f_init = b0 - float(np.sum(sup.env)) * comp0_maint_scalar if sup.i.size else b0
    b_prev = b0
    min_d_lower = float("inf")
    n_bisections = 0
    accepted_mesh = []
    schedule = [] if record_schedule else None
    shadow_schedule = [] if track_shadow else None
    ext_work_align = 0.0

    def run_interval(u_c, x_c, xs_c, dt, depth, w_trip=None):
        nonlocal b_prev, min_d_lower, n_bisections, ext_work_align
        res = step_once(u_c, x_c, xs_c, dt, w_trip)
        if res is not None:
            u_n, x_n, xs_n, (w0, wm, w1), xs_trip = res
            if certify:
                b_next = _non_maint_energy(sup, lam, u_n, w1)
                d_maint_up = float(np.sum(sup.env * clr_cost_slope(x_n, r_clr) * (x_n - x_c))) if live_x else 0.0
                d_lower = (b_next - b_prev) - d_maint_up
                if np.isfinite(d_lower) and d_lower >= CERT_TOL:
                    min_d_lower = min(min_d_lower, float(d_lower))
                    b_prev = b_next
                    accepted_mesh.append(dt)
                    if record_schedule:
                        schedule.append((dt, w0.copy(), wm.copy(), w1.copy()))
                    if track_shadow:
                        shadow_schedule.append((dt, xs_trip[0].copy(), xs_trip[1].copy(), xs_trip[2].copy()))
                    return u_n, x_n, xs_n
            else:
                # Prescribed-K trajectory: record external bond work at midpoint state
                v_c = center_rows(u_c)
                v_n = center_rows(u_n)
                c_avg = 0.5 * ((v_c @ v_c.T)[sup.i, sup.j] + (v_n @ v_n.T)[sup.i, sup.j])
                ext_work_align += float(np.sum((w1 - w0) * c_avg))
                b_prev = _non_maint_energy(sup, lam, u_n, w1)
                accepted_mesh.append(dt)
                return u_n, x_n, xs_n

        require(not prescribed and depth < MAX_BISECT,
                f"Dense free-capital certification failed at depth {depth} (mode={mode})")
        n_bisections += 1
        u_h, x_h, xs_h = run_interval(u_c, x_c, xs_c, 0.5 * dt, depth + 1, None)
        return run_interval(u_h, x_h, xs_h, 0.5 * dt, depth + 1, None)

    for seg in intervals:
        dt = seg[0]
        w_trip = (seg[1], seg[2], seg[3]) if prescribed else None
        u, x, x_shad = run_interval(u, x, x_shad, dt, 0, w_trip)

    if certify:
        if live_x:
            f_final = _free_capital_components(sup, lam, u, x, r_clr)["F"]
        else:
            f_final = b_prev - (float(np.sum(sup.env)) * comp0_maint_scalar if sup.i.size else 0.0)
    else:
        f_final = None

    w_final = intervals[-1][3] if prescribed else (sup.env * x)
    if prescribed:
        x_init = intervals[0][1] / sup.env if sup.i.size else np.empty(0, dtype=np.float64)
        x_term = w_final / sup.env if sup.i.size else np.empty(0, dtype=np.float64)
        require(np.all(x_init > 0.0) and np.all(x_term > 0.0) and np.isfinite(x_term).all(),
                "Nonpositive or nonfinite recovered prescribed amplitude")
        x_out = x_term
        maint_init = float(np.sum(sup.env * clr_cost_primitive(x_init, r_clr))) if sup.i.size else 0.0
        maint_term = float(np.sum(sup.env * clr_cost_primitive(x_term, r_clr))) if sup.i.size else 0.0
        ext_maint_delta = maint_term - maint_init
        ext_work_net_f = float(ext_work_align) - ext_maint_delta
    else:
        x_out = x
        ext_maint_delta = 0.0
        ext_work_net_f = 0.0

    fill_dense_symmetric(w_buf, sup, w_final)
    w_col = w_buf.mean(axis=0, keepdims=True)
    c_final = w_buf - w_col - w_col.T + float(w_buf.mean())
    centered_op_frob = float(np.linalg.norm(c_final, ord="fro"))

    v_fin = center_rows(u)
    cu_fin = u.T @ u
    cv_fin = v_fin.T @ v_fin
    pr_raw = float((n * n) / max(float(np.sum(cu_fin * cu_fin)), 1e-30))
    pr_cent = float((np.sum(v_fin * v_fin) ** 2) / max(float(np.sum(cv_fin * cv_fin)), 1e-30))
    u_mean_sq = float(np.sum(u.mean(axis=0) ** 2))

    out = dict(
        U=u,
        x=x_out,
        w_final=w_final,
        F_init=float(f_init),
        F_final=float(f_final) if certify else None,
        dF_total=float(f_final - f_init) if certify else None,
        min_D_lower=float(min_d_lower) if certify else None,
        certified=bool(certify and min_d_lower >= CERT_TOL),
        n_bisections=int(n_bisections),
        n_steps=int(len(accepted_mesh)),
        mesh=accepted_mesh,
        x_min=float(x_out.min()) if x_out.size else AMP_INIT,
        x_max=float(x_out.max()) if x_out.size else AMP_INIT,
        pr_raw=pr_raw,
        pr_centered=pr_cent,
        u_mean_sq=u_mean_sq,
        centered_w_frob=centered_op_frob,
        ext_work_align=float(ext_work_align) if prescribed else 0.0,
        ext_maint_delta=float(ext_maint_delta) if prescribed else 0.0,
        ext_work_net_F=float(ext_work_net_f) if prescribed else 0.0,
    )
    if record_schedule:
        out["schedule"] = schedule
    if track_shadow:
        out["shadow_schedule"] = shadow_schedule
        out["x_shadow"] = x_shad
    return out


def merge_time_meshes(mesh_a, mesh_b, horizon=HORIZON, tol=1e-12):
    """Exact common refinement of two positive step meshes summing to horizon."""
    ta = np.r_[0.0, np.cumsum(mesh_a)]
    tb = np.r_[0.0, np.cumsum(mesh_b)]
    ta[-1] = float(horizon)
    tb[-1] = float(horizon)
    pts = np.sort(np.r_[ta, tb])
    keep = [pts[0]]
    for p in pts[1:]:
        if p - keep[-1] > tol:
            keep.append(float(p))
    if abs(keep[-1] - horizon) > tol:
        keep.append(float(horizon))
    else:
        keep[-1] = float(horizon)
    return [keep[k + 1] - keep[k] for k in range(len(keep) - 1)]


def build_dense_gain_schedule(sup, live_schedule):
    """Replay live Frobenius off-diagonal bond scale on fixed initial bond shape W_0."""
    w0 = sup.env * AMP_INIT
    n0 = max(sup.w0_norm, 1e-15)
    out = []
    for dt, w_a, w_m, w_b in live_schedule:
        ga = float(np.linalg.norm(w_a)) / n0
        gm = float(np.linalg.norm(w_m)) / n0
        gb = float(np.linalg.norm(w_b)) / n0
        out.append((dt, w0 * ga, w0 * gm, w0 * gb))
    return out


def assign_by_tie_avg_fast(vals_sorted, score, tol=TIE_TOL):
    """Exact vectorized equivalent of reciprocal_physics.assign_by_tie_avg for dense supports."""
    order = np.argsort(score, kind="mergesort")
    s_ord = score[order]
    m = len(order)
    out = np.empty_like(vals_sorted)
    if m == 0:
        return out, 0.0
    out[order] = vals_sorted
    breaks = np.flatnonzero(np.abs(np.diff(s_ord)) > tol) + 1
    if len(breaks) == m - 1:
        return out, 0.0
    starts = np.r_[0, breaks]
    stops = np.r_[breaks, m]
    for idx in np.flatnonzero((stops - starts) > 1):
        a, b = int(starts[idx]), int(stops[idx])
        out[order[a:b]] = float(np.mean(vals_sorted[a:b]))
    sq_orig = float(np.sum(vals_sorted ** 2))
    sq_new = float(np.sum(out ** 2))
    return out, abs(sq_orig - sq_new) / max(sq_orig, 1e-12)


def build_dense_rank_schedule(live_schedule, score_triples, marks, tie_avg=False):
    """Assign exact live bond multiset by fixed/shadow edge rank order at every stage."""
    out = []
    max_sq_disc = 0.0
    for (dt, w_a, w_m, w_b), (s_a, s_m, s_b) in zip(live_schedule, score_triples):
        stages = []
        for w_s, sc in ((w_a, s_a), (w_m, s_m), (w_b, s_b)):
            ws = np.sort(w_s)
            if tie_avg:
                arr, disc = assign_by_tie_avg_fast(ws, sc, tol=TIE_TOL)
                max_sq_disc = max(max_sq_disc, disc)
            else:
                arr = assign_by_marked_order(ws, sc, marks)
            stages.append(arr)
        out.append((dt, stages[0], stages[1], stages[2]))
    return out, float(max_sq_disc)


def dense_bond_diagnostics(sup, s_tt, u0, live_run, froz_run, z_live_tr, z_froz_tr):
    """Comprehensive outcome-blind physical diagnostics for dense full-field living CLR."""
    n = sup.n
    w0 = sup.env * AMP_INIT
    wf = live_run["w_final"]
    xf = live_run["x"]
    xs = froz_run["x_shadow"]
    ws = sup.env * xs

    # Relative displacement before and after optimal global gain removal
    n0 = max(float(np.linalg.norm(w0)), 1e-15)
    nf = max(float(np.linalg.norm(wf)), 1e-15)
    rel_disp = float(np.linalg.norm(wf - w0) / n0)
    gain_opt = float(np.dot(wf, w0) / max(float(np.dot(w0, w0)), 1e-30))
    post_gain_disp = float(np.linalg.norm(wf - gain_opt * w0) / nf)

    # Edge motion statistics
    v_fin = center_rows(live_run["U"])
    c_fin = (v_fin @ v_fin.T)[sup.i, sup.j]
    frac_grow = float(np.mean(xf > AMP_INIT))
    frac_lt_half = float(np.mean(xf < 0.5 * AMP_INIT))
    frac_above_stat = float(np.mean(c_fin > 4.0 / R_CLR))

    # Effective degree & rank-band weight shares (top-25, 26-100, 101+) per row
    w_mat0 = np.zeros((n, n), dtype=np.float64)
    w_matf = np.zeros((n, n), dtype=np.float64)
    w_mat0[sup.i, sup.j] = w0
    w_mat0[sup.j, sup.i] = w0
    w_matf[sup.i, sup.j] = wf
    w_matf[sup.j, sup.i] = wf

    row_s0 = w_mat0.sum(axis=1)
    row_sf = w_matf.sum(axis=1)
    eff_deg0 = float(np.median((row_s0 ** 2) / np.maximum(np.sum(w_mat0 ** 2, axis=1), 1e-30)))
    eff_degf = float(np.median((row_sf ** 2) / np.maximum(np.sum(w_matf ** 2, axis=1), 1e-30)))

    # Initial off-diagonal row ranks (0 = strongest neighbor, N-2 = weakest)
    s_off = s_tt.copy()
    np.fill_diagonal(s_off, -1.0)
    order_rows = np.argsort(-s_off, axis=1, kind="mergesort")
    k1 = min(25, n - 1)
    k2 = min(100, n - 1)
    top25_idx = order_rows[:, :k1]
    mid_idx = order_rows[:, k1:k2]
    tail_idx = order_rows[:, k2:n - 1]
    rows_ar = np.arange(n)[:, None]

    share0_25 = float(np.mean(w_mat0[rows_ar, top25_idx].sum(axis=1) / np.maximum(row_s0, 1e-30)))
    sharef_25 = float(np.mean(w_matf[rows_ar, top25_idx].sum(axis=1) / np.maximum(row_sf, 1e-30)))
    share0_mid = float(np.mean(w_mat0[rows_ar, mid_idx].sum(axis=1) / np.maximum(row_s0, 1e-30))) if mid_idx.size else 0.0
    sharef_mid = float(np.mean(w_matf[rows_ar, mid_idx].sum(axis=1) / np.maximum(row_sf, 1e-30))) if mid_idx.size else 0.0
    share0_tail = float(np.mean(w_mat0[rows_ar, tail_idx].sum(axis=1) / np.maximum(row_s0, 1e-30))) if tail_idx.size else 0.0
    sharef_tail = float(np.mean(w_matf[rows_ar, tail_idx].sum(axis=1) / np.maximum(row_sf, 1e-30))) if tail_idx.size else 0.0

    # Top-25 neighbor retention after living CLR
    w_off_f = w_matf.copy()
    np.fill_diagonal(w_off_f, -1.0)
    top25_f = np.argsort(-w_off_f, axis=1, kind="mergesort")[:, :k1]
    top25_overlap = float(np.mean([len(set(top25_idx[r]) & set(top25_f[r])) / k1 for r in range(n)]))

    # Centered Gram displacement & insertion Gram displacement
    v0 = center_rows(u0)
    gc0 = v0 @ v0.T
    gcf = v_fin @ v_fin.T
    cent_gram_disp = float(np.linalg.norm(gcf - gc0, ord="fro") / max(float(np.linalg.norm(gc0, ord="fro")), 1e-30))
    g_ins_l = z_live_tr @ z_live_tr.T
    g_ins_f = z_froz_tr @ z_froz_tr.T
    ins_gram_disp = float(np.linalg.norm(g_ins_l - g_ins_f, ord="fro") / max(float(np.linalg.norm(g_ins_f, ord="fro")), 1e-30))

    # Live vs shadow edge-ordering disagreement (Spearman via exact float ranks)
    rl = np.empty(len(wf), dtype=np.float64)
    rs = np.empty(len(ws), dtype=np.float64)
    rl[np.argsort(wf, kind="mergesort")] = np.arange(len(wf), dtype=np.float64)
    rs[np.argsort(ws, kind="mergesort")] = np.arange(len(ws), dtype=np.float64)
    rl -= rl.mean()
    rs -= rs.mean()
    shadow_spearman = float(np.dot(rl, rs) / max(float(np.linalg.norm(rl) * np.linalg.norm(rs)), 1e-30))
    shadow_rel_disp = float(np.linalg.norm(wf - ws) / nf)

    return dict(
        x_min=float(xf.min()),
        x_max=float(xf.max()),
        x_above_exp_floor=bool(float(xf.min()) >= EXP_POS_FLOOR),
        rel_bond_disp=rel_disp,
        post_gain_bond_disp=post_gain_disp,
        frac_grow=frac_grow,
        frac_lt_half=frac_lt_half,
        frac_above_stat=frac_above_stat,
        eff_deg_init=eff_deg0,
        eff_deg_final=eff_degf,
        share_top25_init=share0_25,
        share_top25_final=sharef_25,
        share_26_100_init=share0_mid,
        share_26_100_final=sharef_mid,
        share_101p_init=share0_tail,
        share_101p_final=sharef_tail,
        top25_retention=top25_overlap,
        centered_gram_disp=cent_gram_disp,
        insertion_gram_disp=ins_gram_disp,
        live_vs_shadow_spearman=shadow_spearman,
        live_vs_shadow_rel_disp=shadow_rel_disp,
    )

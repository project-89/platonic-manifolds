"""M3D-18 Physics. Two-sheet reciprocal living coupled-oscillator lattice with weighted-amplitude CLR."""

from dataclasses import dataclass
import numpy as np
from scipy.special import i0e, i1e

from experiments.molecular_2d_alignment.align import frame, project
from experiments.molecular_2d_alignment.language import unit
from zero_nn.coherence_capital import (CoherenceCapitalBath,
                                       insert_online_coherence_capital as insert)

from .adapter import require

# Locked M3D-18 physical constants (RECIPROCAL_PROTOCOL.md §1.4)
R_CLR = 16.0
ETA = 1.0
MU_U = 1.0
MU_V = 1.0
RHO = 0.5
AMP_INIT = 2.0
HORIZON = 4.0
STEPS = 32
REFINE_STEPS = 64
D_MOL = 256
D_QWEN = 256
D_ATC = 27
CERT_TOL = -1e-11
MAX_BISECT = 4
TIE_TOL = 1e-12

# 16-point Gauss-Legendre nodes/weights on [0, 1] for maintenance primitive M_r(x) = int_1^x 2s/(r R(s)) ds
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
_GL_U = 0.5 * (_GL_X + 1.0)
_GL_WT = 0.5 * _GL_W


@dataclass(frozen=True)
class EdgeSupport:
    """Fixed undirected upper-triangle edge support with positive envelopes a_e = K^0_e / 2."""
    n: int
    i: np.ndarray
    j: np.ndarray
    env: np.ndarray
    k0_frob: float


def bessel_r0(x):
    """Exact bulk CLR alignment response R_0(x) = I_1(x) / I_0(x) via exponentially scaled Bessels."""
    x = np.asarray(x, dtype=np.float64)
    return i1e(x) / i0e(x)


def clr_cost_slope(x, r=R_CLR):
    """Exact maintenance slope M_r'(x) = 2x / (r R_0(x))."""
    x = np.asarray(x, dtype=np.float64)
    return (2.0 * x) / (r * bessel_r0(x))


def clr_cost_primitive(x, r=R_CLR):
    """Maintenance primitive M_r(x) = int_1^x 2s/(r R_0(s)) ds via 16-pt Gauss-Legendre quadrature."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return np.zeros_like(x)
    pts = 1.0 + (x[:, None] - 1.0) * _GL_U[None, :]
    vals = (2.0 * pts) / (r * (i1e(pts) / i0e(pts)))
    return (x - 1.0) * (vals @ _GL_WT)


def extract_support(k0):
    """Extract fixed undirected upper-triangle support and envelopes a_e = K^0_e / 2."""
    n = k0.shape[0]
    require(k0.shape == (n, n) and np.isfinite(k0).all() and k0.min() >= 0.0, "Invalid K^0")
    iu, ju = np.triu_indices(n, k=1)
    vals = k0[iu, ju]
    mask = vals > 0.0
    env = 0.5 * vals[mask]
    k0_frob = float(np.sqrt(2.0 * np.sum(vals[mask] ** 2))) if np.any(mask) else 0.0
    return EdgeSupport(n=n, i=iu[mask], j=ju[mask], env=env, k0_frob=k0_frob)


def fill_symmetric(buf, sup, w):
    """Write symmetric sparse edge weights into preallocated (N, N) buffer."""
    buf.fill(0.0)
    if sup.i.size:
        buf[sup.i, sup.j] = w
        buf[sup.j, sup.i] = w
    return buf


def build_env_q(qwen_tr, k_nn=25):
    """Build Environment Q (reference Qwen L14 only) oscillators V_0 and normalized graph L^0."""
    n = len(qwen_tr)
    q_fit = project(qwen_tr, qwen_tr)
    require(q_fit[2] >= D_QWEN, f"Short Qwen reference chart rank: {q_fit[2]}")
    v0 = unit(frame(q_fit, D_QWEN)[0])
    sim = 0.5 * (1.0 + v0 @ v0.T)
    np.fill_diagonal(sim, 0.0)
    sup = np.argpartition(-sim, k_nn, axis=1)[:, :k_nn]
    edges = np.zeros_like(sim)
    edges[np.arange(n)[:, None], sup] = sim[np.arange(n)[:, None], sup]
    sym = np.maximum(edges, edges.T)
    deg = sym.sum(1)
    require(np.all(deg > 0.0), "Isolated node in Environment Q graph")
    inv_sqrt = 1.0 / np.sqrt(deg)
    l0 = (sym * inv_sqrt[:, None]) * inv_sqrt[None, :]
    l0 = 0.5 * (l0 + l0.T)
    return v0, l0, dict(singletons=0, dim=D_QWEN)


def build_env_p(y_tr, n_classes=D_ATC):
    """Build Environment P (reference 27D one-hot ATC-2 only) oscillators V_0 and co-class L^0."""
    n = len(y_tr)
    y_tr = np.asarray(y_tr, dtype=int)
    require(y_tr.min() >= 0 and y_tr.max() < n_classes, "Invalid class label in Env P")
    v0 = np.zeros((n, n_classes), dtype=np.float64)
    v0[np.arange(n), y_tr] = 1.0
    counts = np.bincount(y_tr, minlength=n_classes)
    same = y_tr[:, None] == y_tr[None, :]
    np.fill_diagonal(same, False)
    denom = np.maximum(counts[y_tr] - 1, 1).astype(np.float64)
    l0 = np.where(same, 1.0 / denom[:, None], 0.0)
    l0 = 0.5 * (l0 + l0.T)
    return v0, l0, dict(singletons=int(np.sum(counts == 1)), dim=n_classes)


def sham_env(v0, l0, seed):
    """Single preregistered cyclic derangement P jointly transforming V_0 and L^0."""
    n = len(v0)
    cycle = np.random.default_rng([seed, 404]).permutation(n)
    perm = np.empty(n, dtype=int)
    perm[cycle] = np.roll(cycle, 1)
    require(not np.any(perm == np.arange(n)), "Sham permutation has fixed point")
    return v0[perm].copy(), l0[np.ix_(perm, perm)].copy()


def initial_crowding(k0, z0):
    """Frozen crowding coefficient lambda = <K^0, G_0> / ||G_0||_F^2 preserving initial tangent field."""
    c_cov = z0.T @ z0
    frob_sq = float(np.sum(c_cov * c_cov))
    i_phi = float(np.sum((k0 @ z0) * z0))
    require(frob_sq > 0.0 and i_phi > 0.0, "Degenerate initial crowding")
    return i_phi / frob_sq, i_phi


def make_edge_marks(n_edges, seed, tag):
    """Deterministic split-seeded distinct tie-breaking marks on undirected edges."""
    return np.random.default_rng([int(seed), int(tag)]).permutation(n_edges).astype(np.float64)


def assign_by_marked_order(vals_sorted, score, marks):
    """Exact multiset assignment by canonical lexicographic (score, marks) order."""
    order = np.lexsort((marks, score))
    out = np.empty_like(vals_sorted)
    out[order] = vals_sorted
    return out


def assign_by_tie_avg(vals_sorted, score, tol=TIE_TOL):
    """Tie-averaging sensitivity rank assignment; returns (weights, rel_sq_norm_diff)."""
    order = np.argsort(score, kind="mergesort")
    s_ord = score[order]
    out = np.empty_like(vals_sorted)
    m = len(order)
    start = 0
    while start < m:
        stop = start + 1
        while stop < m and abs(s_ord[stop] - s_ord[stop - 1]) <= tol:
            stop += 1
        if stop - start > 1:
            out[order[start:stop]] = float(np.mean(vals_sorted[start:stop]))
        else:
            out[order[start]] = vals_sorted[start]
        start = stop
    sq_orig = float(np.sum(vals_sorted ** 2))
    sq_new = float(np.sum(out ** 2))
    rel_diff = abs(sq_orig - sq_new) / max(sq_orig, 1e-12)
    return out, rel_diff


def _row_norm(z):
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    require(np.all(norms > 1e-12) and np.isfinite(norms).all(), "Degenerate oscillator norm")
    return z / norms


def _cross_inner(u_a, v_b):
    hu = u_a - u_a.mean(0, keepdims=True)
    hv = v_b - v_b.mean(0, keepdims=True)
    m = hu.T @ hv
    return float(np.sum(m * m))


def _non_maint_energy(sup_u, sup_v, lam_u, lam_v, beta, u, v, w_u, w_v):
    eu = float(2.0 * np.sum(w_u * np.sum(u[sup_u.i] * u[sup_u.j], axis=1))) if sup_u.i.size else 0.0
    ev = float(2.0 * np.sum(w_v * np.sum(v[sup_v.i] * v[sup_v.j], axis=1))) if sup_v.i.size else 0.0
    cu = u.T @ u
    cv = v.T @ v
    crowd_u = 0.25 * lam_u * float(np.sum(cu * cu))
    crowd_v = 0.25 * lam_v * float(np.sum(cv * cv))
    c_cross = 0.5 * beta * _cross_inner(u, v) if beta != 0.0 else 0.0
    return (0.5 * eu - crowd_u) + (0.5 * ev - crowd_v) + c_cross


def _components(sup_u, sup_v, lam_u, lam_v, beta, u, v, x, y, r=R_CLR):
    if sup_u.i.size:
        gu_e = np.sum(u[sup_u.i] * u[sup_u.j], axis=1)
        f_u = float(np.sum(sup_u.env * (x * gu_e - clr_cost_primitive(x, r))))
    else:
        f_u = 0.0
    cu = u.T @ u
    f_u -= 0.25 * lam_u * float(np.sum(cu * cu))
    if sup_v.i.size:
        gv_e = np.sum(v[sup_v.i] * v[sup_v.j], axis=1)
        f_v = float(np.sum(sup_v.env * (y * gv_e - clr_cost_primitive(y, r))))
    else:
        f_v = 0.0
    cv = v.T @ v
    f_v -= 0.25 * lam_v * float(np.sum(cv * cv))
    c_x = 0.5 * beta * _cross_inner(u, v) if beta != 0.0 else 0.0
    return dict(F_U=f_u, F_V=f_v, C_cross=c_x, F_total=f_u + f_v + c_x)


def evolve_two_sheet(
    sup_u, u0, lam_u,
    sup_v, v0, lam_v,
    beta,
    mode="recip_live",
    steps=STEPS,
    horizon=HORIZON,
    r_clr=R_CLR,
    eta=ETA,
    mu_u=MU_U,
    mu_v=MU_V,
    k_schedule=None,
    record_schedule=False,
    track_shadow=False,
):
    """Integrate the coupled two-sheet system via simultaneous projected midpoint steps."""
    n = sup_u.n
    u = _row_norm(np.asarray(u0, dtype=np.float64))
    v = _row_norm(np.asarray(v0, dtype=np.float64))
    x = np.full(sup_u.env.shape, AMP_INIT, dtype=np.float64)
    y = np.full(sup_v.env.shape, AMP_INIT, dtype=np.float64)
    x_shad = x.copy() if track_shadow else None

    if mode == "recip_live":
        beta_u, beta_v, evolve_u, evolve_v, live_x, live_y = beta, beta, True, True, True, True
        certify = True
    elif mode == "autonomous":
        beta_u, beta_v, evolve_u, evolve_v, live_x, live_y = 0.0, 0.0, True, False, True, False
        certify = True
    elif mode == "autonomous_frozen_k":
        beta_u, beta_v, evolve_u, evolve_v, live_x, live_y = 0.0, 0.0, True, False, False, False
        certify = True
    elif mode == "oneway_clamped":
        beta_u, beta_v, evolve_u, evolve_v, live_x, live_y = beta, 0.0, True, False, True, False
        certify = True
    elif mode == "oneway_evolving":
        beta_u, beta_v, evolve_u, evolve_v, live_x, live_y = beta, 0.0, True, True, True, True
        certify = True
    elif mode == "recip_frozen_k":
        beta_u, beta_v, evolve_u, evolve_v, live_x, live_y = beta, beta, True, True, False, True
        certify = True
    elif mode == "recip_frozen_l":
        beta_u, beta_v, evolve_u, evolve_v, live_x, live_y = beta, beta, True, True, True, False
        certify = True
    elif mode == "recip_frozen_both":
        beta_u, beta_v, evolve_u, evolve_v, live_x, live_y = beta, beta, True, True, False, False
        certify = True
    elif mode == "prescribed_k":
        require(k_schedule is not None, "prescribed_k requires k_schedule")
        beta_u, beta_v, evolve_u, evolve_v, live_x, live_y = beta, beta, True, True, False, True
        certify = True
    else:
        raise ValueError(f"Unknown reciprocal mode: {mode}")

    k_buf = np.zeros((n, n), dtype=np.float64)
    l_buf = np.zeros((n, n), dtype=np.float64)

    def rhs(uc, vc, w_u, w_v, xc, yc):
        if evolve_u:
            fill_symmetric(k_buf, sup_u, w_u)
            au = k_buf @ uc - lam_u * (uc @ (uc.T @ uc))
            if beta_u != 0.0:
                hu = uc - uc.mean(0, keepdims=True)
                hv = vc - vc.mean(0, keepdims=True)
                au = au + beta_u * (hv @ (hv.T @ hu))
            du = mu_u * (au - np.sum(uc * au, axis=1, keepdims=True) * uc)
        else:
            du = None
        if evolve_v:
            fill_symmetric(l_buf, sup_v, w_v)
            av = l_buf @ vc - lam_v * (vc @ (vc.T @ vc))
            if beta_v != 0.0:
                hu = uc - uc.mean(0, keepdims=True)
                hv = vc - vc.mean(0, keepdims=True)
                av = av + beta_v * (hu @ (hu.T @ hv))
            dv = mu_v * (av - np.sum(vc * av, axis=1, keepdims=True) * vc)
        else:
            dv = None
        if live_x and sup_u.i.size:
            gu_e = np.sum(uc[sup_u.i] * uc[sup_u.j], axis=1)
            dx = eta * (bessel_r0(xc) * gu_e - (2.0 * xc) / r_clr)
        else:
            dx = None
        if live_y and sup_v.i.size:
            gv_e = np.sum(vc[sup_v.i] * vc[sup_v.j], axis=1)
            dy = eta * (bessel_r0(yc) * gv_e - (2.0 * yc) / r_clr)
        else:
            dy = None
        return du, dv, dx, dy

    comp0 = _components(sup_u, sup_v, lam_u, lam_v, beta_u, u, v, x, y, r_clr)
    pr_u0 = float((n * n) / np.sum((u.T @ u) ** 2))
    pr_v0 = float((n * n) / np.sum((v.T @ v) ** 2))

    schedule = [] if record_schedule else None
    shadow_sched = [] if track_shadow else None
    min_dlow = float("inf")
    bisections = 0
    work_u = 0.0
    work_v = 0.0
    ctrl_work = 0.0

    def midpoint_substep(u_c, v_c, x_c, y_c, xs_c, h_sub, w_u_pair=None):
        w_u0 = w_u_pair[0] if w_u_pair is not None else sup_u.env * x_c
        w_v0 = sup_v.env * y_c
        du1, dv1, dx1, dy1 = rhs(u_c, v_c, w_u0, w_v0, x_c, y_c)
        uh = _row_norm(u_c + 0.5 * h_sub * du1) if du1 is not None else u_c
        vh = _row_norm(v_c + 0.5 * h_sub * dv1) if dv1 is not None else v_c
        xh = x_c + 0.5 * h_sub * dx1 if dx1 is not None else x_c
        yh = y_c + 0.5 * h_sub * dy1 if dy1 is not None else y_c
        if xs_c is not None and sup_u.i.size:
            gu1 = np.sum(u_c[sup_u.i] * u_c[sup_u.j], axis=1)
            dxs1 = eta * (bessel_r0(xs_c) * gu1 - (2.0 * xs_c) / r_clr)
            xsh = xs_c + 0.5 * h_sub * dxs1
        else:
            xsh = xs_c

        w_um = w_u_pair[1] if w_u_pair is not None else sup_u.env * xh
        w_vm = sup_v.env * yh
        du2, dv2, dx2, dy2 = rhs(uh, vh, w_um, w_vm, xh, yh)
        un = _row_norm(u_c + h_sub * du2) if du2 is not None else u_c
        vn = _row_norm(v_c + h_sub * dv2) if dv2 is not None else v_c
        xn = x_c + h_sub * dx2 if dx2 is not None else x_c
        yn = y_c + h_sub * dy2 if dy2 is not None else y_c
        if xs_c is not None and sup_u.i.size:
            gu2 = np.sum(uh[sup_u.i] * uh[sup_u.j], axis=1)
            dxs2 = eta * (bessel_r0(xsh) * gu2 - (2.0 * xsh) / r_clr)
            xsn = xs_c + h_sub * dxs2
        else:
            xsn = xs_c
        return un, vn, xn, yn, xsn, w_u0, w_um, (sup_u.env * xsh if xsh is not None else None)

    def advance(u_c, v_c, x_c, y_c, xs_c, h_sub, depth, w_u_pair=None):
        nonlocal min_dlow, bisections, work_u, work_v, ctrl_work
        un, vn, xn, yn, xsn, w_u0, w_um, ws_m = midpoint_substep(
            u_c, v_c, x_c, y_c, xs_c, h_sub, w_u_pair=w_u_pair
        )
        if w_u_pair is not None and sup_u.i.size:
            x_eff_0 = w_u0 / sup_u.env
            x_eff_1 = w_u_pair[2] / sup_u.env
            w_u1 = w_u_pair[2]
        else:
            x_eff_0 = x_c
            x_eff_1 = xn
            w_u1 = sup_u.env * xn
        ok_pos = (
            np.isfinite(un).all() and np.isfinite(vn).all()
            and np.isfinite(x_eff_1).all() and np.isfinite(yn).all()
            and (not sup_u.i.size or (float(x_eff_0.min()) > 0.0 and float(x_eff_1.min()) > 0.0))
            and (not sup_v.i.size or float(yn.min()) > 0.0)
            and (xsn is None or (np.isfinite(xsn).all() and (not sup_u.i.size or float(xsn.min()) > 0.0)))
        )
        if certify:
            w_v1 = sup_v.env * yn
            b0 = _non_maint_energy(sup_u, sup_v, lam_u, lam_v, beta_u, u_c, v_c, w_u0, sup_v.env * y_c)
            b1 = _non_maint_energy(sup_u, sup_v, lam_u, lam_v, beta_u, un, vn, w_u1, w_v1)
            mu_term = (float(np.sum(sup_u.env * clr_cost_slope(x_eff_1, r_clr) * (x_eff_1 - x_eff_0)))
                       if ((live_x or w_u_pair is not None) and sup_u.i.size) else 0.0)
            mv_term = (float(np.sum(sup_v.env * clr_cost_slope(yn, r_clr) * (yn - y_c)))
                       if (live_y and sup_v.i.size) else 0.0)
            dlow = (b1 - b0) - mu_term - mv_term
            if not (ok_pos and np.isfinite(dlow) and dlow >= CERT_TOL):
                require(depth < MAX_BISECT and w_u_pair is None,
                        f"Certified capital ascent failed (mode={mode}, dlow={dlow})")
                bisections += 1
                u1, v1, x1, y1, xs1 = advance(u_c, v_c, x_c, y_c, xs_c, 0.5 * h_sub, depth + 1)
                return advance(u1, v1, x1, y1, xs1, 0.5 * h_sub, depth + 1)
            min_dlow = min(min_dlow, dlow)
        else:
            require(ok_pos, f"Nonfinite or nonpositive state in mode={mode}")

        if beta_u != 0.0:
            a1b1 = _cross_inner(un, vn)
            a0b0 = _cross_inner(u_c, v_c)
            a1b0 = _cross_inner(un, v_c)
            a0b1 = _cross_inner(u_c, vn)
            work_u += 0.25 * beta_u * (a1b1 + a1b0 - a0b1 - a0b0)
            work_v += 0.25 * beta_u * (a1b1 + a0b1 - a1b0 - a0b0)

        if w_u_pair is not None and sup_u.i.size:
            gu0 = np.sum(u_c[sup_u.i] * u_c[sup_u.j], axis=1)
            gu1 = np.sum(un[sup_u.i] * un[sup_u.j], axis=1)
            w_end = w_u_pair[2]
            ctrl_work += float(np.sum((w_end - w_u0) * 0.5 * (gu0 + gu1)))

        if schedule is not None:
            schedule.append((h_sub, w_u0.copy(), w_um.copy(), (sup_u.env * xn).copy()))
        if shadow_sched is not None and xs_c is not None:
            shadow_sched.append((h_sub, (sup_u.env * xs_c).copy(), ws_m.copy(), (sup_u.env * xsn).copy()))
        return un, vn, xn, yn, xsn

    if mode == "prescribed_k":
        for h_sub, w0, wm, w1 in k_schedule:
            u, v, x, y, x_shad = advance(u, v, x, y, x_shad, h_sub, 0, w_u_pair=(w0, wm, w1))
        w_start = k_schedule[0][1] if len(k_schedule) else sup_u.env * AMP_INIT
        w_final = k_schedule[-1][3] if len(k_schedule) else sup_u.env * AMP_INIT
        x0_eff = np.where(sup_u.env > 0, w_start / sup_u.env, AMP_INIT)
        x_eff = np.where(sup_u.env > 0, w_final / sup_u.env, AMP_INIT)
        ctrl_maint_delta = (float(np.sum(sup_u.env * (
            clr_cost_primitive(x_eff, r_clr) - clr_cost_primitive(x0_eff, r_clr)
        ))) if sup_u.i.size else 0.0)
        ctrl_work_align = float(ctrl_work)
        ctrl_work_net_f = ctrl_work_align - ctrl_maint_delta
    else:
        h = horizon / steps
        for _ in range(steps):
            u, v, x, y, x_shad = advance(u, v, x, y, x_shad, h, 0)
        w_final = sup_u.env * x
        x_eff = x
        ctrl_work_align = 0.0
        ctrl_maint_delta = 0.0
        ctrl_work_net_f = 0.0

    oneway_ext_work = float(work_v) if (beta_u != 0.0 and beta_v == 0.0) else 0.0

    comp1 = _components(sup_u, sup_v, lam_u, lam_v, beta_u, u, v, x_eff, y, r_clr)
    pr_u1 = float((n * n) / np.sum((u.T @ u) ** 2))
    pr_v1 = float((n * n) / np.sum((v.T @ v) ** 2))
    w0_vec = sup_u.env * AMP_INIT
    k_motion = (float(np.linalg.norm(w_final - w0_vec) / max(np.linalg.norm(w0_vec), 1e-12))
                if sup_u.i.size else 0.0)
    gain_ratio = float(np.linalg.norm(w_final) / max(np.linalg.norm(w0_vec), 1e-12)) if sup_u.i.size else 1.0
    post_gain_res = (float(np.linalg.norm(w_final - gain_ratio * w0_vec) / max(np.linalg.norm(w_final), 1e-12))
                     if sup_u.i.size else 0.0)
    ratios = w_final / np.maximum(w0_vec, 1e-15) if sup_u.i.size else np.ones(0)
    u_cent = u - u.mean(0, keepdims=True)
    rank_u = int(np.sum(np.linalg.svd(u_cent, compute_uv=False) > 1e-10))

    diag = dict(
        mode=mode,
        lam_u=float(lam_u),
        lam_v=float(lam_v),
        beta_u=float(beta_u),
        beta_v=float(beta_v),
        pr_u0=pr_u0,
        pr_u1=pr_u1,
        pr_v0=pr_v0,
        pr_v1=pr_v1,
        pr_ratio_u=pr_u1 / max(pr_u0, 1e-12),
        rank_u=rank_u,
        k_motion=k_motion,
        post_gain_res=post_gain_res,
        grow_frac=float(np.mean(ratios > 1.0)) if ratios.size else 0.0,
        atten_half_frac=float(np.mean(ratios < 0.5)) if ratios.size else 0.0,
        k_ratio_min=float(ratios.min()) if ratios.size else 1.0,
        k_ratio_med=float(np.median(ratios)) if ratios.size else 1.0,
        k_ratio_max=float(ratios.max()) if ratios.size else 1.0,
        min_dlow=float(min_dlow) if certify else None,
        bisections=int(bisections),
        certified=bool(certify and min_dlow >= CERT_TOL),
        dF_U=float(comp1["F_U"] - comp0["F_U"]),
        dF_V=float(comp1["F_V"] - comp0["F_V"]),
        dC_cross=float(comp1["C_cross"] - comp0["C_cross"]),
        dF_total=float(comp1["F_total"] - comp0["F_total"]),
        work_u=float(work_u),
        work_v=float(work_v),
        oneway_ext_work=oneway_ext_work,
        ctrl_work_align=ctrl_work_align,
        ctrl_maint_delta=ctrl_maint_delta,
        ctrl_work_net_F=ctrl_work_net_f,
    )
    return dict(
        U=u,
        V=v,
        x=x_eff,
        y=y,
        w_u=w_final,
        x_shadow=x_shad,
        schedule=schedule,
        shadow_schedule=shadow_sched,
        diag=diag,
    )


def build_gain_schedule(sup_u, live_schedule):
    """Replay live Frobenius norm ratio on K^0 at every base/midpoint/end stage."""
    w0 = sup_u.env * AMP_INIT
    n0 = max(float(np.linalg.norm(w0)), 1e-15)
    out = []
    for h_sub, w_b, w_m, w_e in live_schedule:
        out.append((
            h_sub,
            w0 * (float(np.linalg.norm(w_b)) / n0),
            w0 * (float(np.linalg.norm(w_m)) / n0),
            w0 * (float(np.linalg.norm(w_e)) / n0),
        ))
    return out


def build_rank_schedule(live_schedule, score_schedule, marks, tie_avg=False):
    """Replay live effective bond multiset in prescribed rank order at every stage."""
    out = []
    max_sq_disc = 0.0
    for (h_sub, w_b, w_m, w_e), s_tuple in zip(live_schedule, score_schedule):
        sb, sm, se = s_tuple
        if tie_avg:
            ab, db = assign_by_tie_avg(np.sort(w_b), sb)
            am, dm = assign_by_tie_avg(np.sort(w_m), sm)
            ae, de = assign_by_tie_avg(np.sort(w_e), se)
            max_sq_disc = max(max_sq_disc, db, dm, de)
        else:
            ab = assign_by_marked_order(np.sort(w_b), sb, marks)
            am = assign_by_marked_order(np.sort(w_m), sm, marks)
            ae = assign_by_marked_order(np.sort(w_e), se, marks)
        out.append((h_sub, ab, am, ae))
    return out, float(max_sq_disc)


def make_insertion_bath(u_anchors, lam_u, i_phi_0, pr_u=0.0):
    """Construct immutable CoherenceCapitalBath for zero-drift query insertion."""
    n = len(u_anchors)
    c_cov = u_anchors.T @ u_anchors
    return CoherenceCapitalBath(
        Z_anchors=u_anchors,
        C_cov=c_cov,
        gamma_self=float(n * lam_u),
        I_phi=float(i_phi_0),
        pr=float(pr_u),
        capital_value=0.0,
        p=0.5,
        capital_history=(),
        n_accepted_steps=0,
        n_rejected_steps=0,
        monotone_legal=True,
    )


def insert_into_bath(cross_tr, cross_te, u_anchors, lam_u, i_phi_0):
    """Insert references (self-excluded) and held-out queries into immutable U_T bath."""
    bath = make_insertion_bath(u_anchors, lam_u, i_phi_0)
    z_tr = insert(cross_tr, bath)
    z_te = insert(cross_te, bath)
    require(np.isfinite(z_tr).all() and np.isfinite(z_te).all(), "Nonfinite bath insertion")
    return z_tr, z_te

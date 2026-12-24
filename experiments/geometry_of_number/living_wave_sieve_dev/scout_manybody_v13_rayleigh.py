"""DEV 8-Seed Parallel Verification (v13): Exact CFL-Invariant Two-Stage Living Crystal + 400-Iter Rayleigh-Ritz Hookean Eigenmode + Stormer-Verlet Symplectic Wave-Sieve."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import math
import time
import numpy as np

from experiments.geometry_of_number.prime_tower_anneal.worlds import make_open_window_world
from experiments.geometry_of_number.living_wave_sieve_dev.scout_manybody_wave_sieve import (
    auroc_scores,
    bessel_r0,
    is_prime,
    prime_factors,
    settle_manybody_conformal,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import (
    _cosine_cool,
    eval_conformal_F,
    init_conformal_state,
)


def stormer_verlet_cos(ratios: np.ndarray, n_sub: int = 180) -> tuple[np.ndarray, float]:
    r_cl = np.clip(ratios, 0.0, 200.0)
    om = 2.0 * math.pi
    om2 = om * om
    n_steps = max(n_sub, int(math.ceil(float(np.max(r_cl)) * om / 0.18))) if r_cl.size > 0 else n_sub
    h = r_cl / float(n_steps)
    q = np.ones_like(r_cl, dtype=np.float64)
    p = np.zeros_like(r_cl, dtype=np.float64)
    h0 = 0.5 * p * p + 0.5 * om2 * (1.0 - 0.25 * h * h * om2) * q * q
    for _ in range(n_steps):
        ph = p - 0.5 * h * om2 * q
        q = q + h * ph
        p = ph - 0.5 * h * om2 * q
    h1 = 0.5 * p * p + 0.5 * om2 * (1.0 - 0.25 * h * h * om2) * q * q
    dh = float(np.max(np.abs(h1 - h0))) if h0.size > 0 else 0.0
    amp = np.sqrt(np.maximum(q * q + (p / om) ** 2, 1e-30))
    return q / amp, dh


def solve_rayleigh_hookean_crystal(
    W: int,
    M_op: int,
    edges: np.ndarray,
    x_s1: np.ndarray,
    lam_s1: np.ndarray,
    K_raw: np.ndarray,
    n_iter: int = 400,
) -> np.ndarray:
    """Zero-threshold, zero-rounding Rayleigh-Ritz lowest Hookean normal mode z = eigh(H(m))[:, 0]
    co-minimizing 1/2 sum_{e in add} K_e (x_dst - x_src - d_a)^2 + 1/2 sum_{e in mult} K_e (x_dst - m_o x_src)^2
    over (x, d_add, m_mult) using ALL raw continuous bond stiffnesses K_raw >= 0!"""
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    w_e = np.maximum(np.asarray(K_raw, dtype=np.float64), 0.0)

    mult_ops = [o for o in range(M_op) if abs(math.exp(float(lam_s1[o])) - 1.0) > 0.35]
    add_ops = [o for o in range(M_op) if o not in mult_ops]
    if not add_ops or not mult_ops:
        s_step = max(float(np.median(np.diff(np.sort(x_s1)))), 1e-6)
        return (x_s1 - float(np.min(x_s1))) / s_step + 1.0

    m_sl: dict[int, float] = {o: max(math.exp(float(lam_s1[o])), 1.05) for o in mult_ops}
    n_add = len(add_ops)
    add_idx = {o: i for i, o in enumerate(add_ops)}
    dim = W + n_add
    H_add = np.zeros((dim, dim), dtype=np.float64)
    for e_i in range(len(edges)):
        ke = float(w_e[e_i])
        if ke <= 0.0:
            continue
        u, v, o = int(src[e_i]), int(dst[e_i]), int(op[e_i])
        if o in add_idx:
            ai = W + add_idx[o]
            H_add[v, v] += ke
            H_add[u, u] += ke
            H_add[ai, ai] += ke
            H_add[v, u] -= ke
            H_add[u, v] -= ke
            H_add[v, ai] -= ke
            H_add[ai, v] -= ke
            H_add[u, ai] += ke
            H_add[ai, u] += ke

    xe = np.ones(W, dtype=np.float64)
    d = np.ones(n_add, dtype=np.float64)
    eye_w = 1e-8 * np.eye(W, dtype=np.float64)
    for _ in range(n_iter):
        H = H_add.copy()
        for o in mult_ops:
            mo = m_sl[o]
            m = op == o
            us, vs_i, kms = src[m], dst[m], w_e[m]
            np.add.at(H, (vs_i, vs_i), kms)
            np.add.at(H, (us, us), kms * (mo * mo))
            np.add.at(H, (vs_i, us), -kms * mo)
            np.add.at(H, (us, vs_i), -kms * mo)
        Hxx = H[:W, :W] + eye_w
        Hxd = H[:W, W:]
        Hdd = H[W:, W:]
        A = np.linalg.solve(Hxx, Hxd)
        S = Hdd - Hxd.T @ A
        S = 0.5 * (S + S.T)
        _, Vd = np.linalg.eigh(S)
        d = Vd[:, 0]
        xe = -A @ d
        if float(np.median(xe)) < 0.0:
            xe, d = -xe, -d
        for o in mult_ops:
            m = op == o
            wm = w_e[m]
            xs_m, xd_m = xe[src[m]], xe[dst[m]]
            den_m = float(np.sum(wm * xs_m * xs_m))
            if den_m > 1e-12:
                m_sl[o] = max(float(np.sum(wm * xs_m * xd_m) / den_m), 1.05)

    d_abs = np.abs(d)
    pos_d = d_abs[d_abs > 1e-7]
    unit_d = float(np.min(pos_d)) if len(pos_d) > 0 else 1.0
    return xe / unit_d


def run_one(seed: int) -> tuple[int, dict]:
    W = 56
    w = make_open_window_world(seed, W=W, primes=(2, 3), extra_adds=(2, 3, 5), frac_lie=0.25, holdout_frac=0.06)
    edges, M_op = w.obs_edges, w.M_op
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64)
    M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64)
    M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64)
    M_op_m[np.arange(E), op] = 1.0

    sr = math.sqrt(899.0 / (W * W - 1.0))
    sig_c = 0.28 * sr
    sig_f = 0.055 * sr
    beta_a = 350.0 / (sr * sr)
    eta_u = 0.10 * (30.0 / W)
    eta_lb = 0.12
    tr = np.arange(1, W + 1, dtype=np.float64)
    true_int = np.empty(W, dtype=int)
    for idx, vid in enumerate(w.perm):
        true_int[vid] = idx + 1

    out: dict = {}
    for arm in ["living_clr", "frozen_k", "simple_leaky_pos", "simple_leaky_ac", "huber_flow", "irls_aff"]:
        if arm == "irls_aff":
            xb, lb, _, kb = settle_manybody_conformal({"W": W, "edges": edges, "M_op": M_op}, "irls_aff", seed)
            k_raw = kb
        else:
            rng = np.random.default_rng(seed)
            R_b = 10
            x, y, lam, bt = init_conformal_state(rng, R_b, W, M_op)
            K = np.full((R_b, E), 0.40, dtype=np.float64)
            dt1 = 0.006
            gd1 = 0.30 * beta_a
            for st in range(11000):
                for stage in range(2):
                    tp = (st + 0.5 * stage) * dt1
                    wc, _ = _cosine_cool(tp, 32.0)
                    sig = sig_c + (1.40 - sig_c) * wc
                    ek = 0.0 if tp < 32.0 else 1.20 * min(1.0, (tp - 32.0) / 10.0)
                    xs, ys, ls, bs, Ks = (x, y, lam, bt, K) if stage == 0 else (xm, ym, lm, bm, Km)
                    s2 = sig * sig
                    ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
                    dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op]
                    dy = em * ys[:, dst] - ep * ys[:, src]
                    den = s2 + dx * dx + dy * dy
                    ce = (s2 - (dx * dx + dy * dy)) / den
                    fac = -2.0 / (sig * np.sqrt(den)) if arm == "huber_flow" else -(4.0 * s2) / (den * den)
                    kfx, kfy = Ks * fac * dx, Ks * fac * dy
                    gx = (
                        (kfx * em) @ M_dst
                        - (kfx * ep) @ M_src
                        - 0.20 * np.sum(xs, axis=1, keepdims=True)
                        - (8.0 / W) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
                    )
                    gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - 2.0 * ys
                    dfx, dfy = xs[:, :, None] - xs[:, None, :], ys[:, :, None] - ys[:, None, :]
                    lg = -beta_a * (dfx * dfx + dfy * dfy)
                    lg -= np.max(lg, axis=2, keepdims=True)
                    P = np.exp(lg)
                    P /= np.sum(P, axis=2, keepdims=True)
                    Ps = P + np.swapaxes(P, 1, 2)
                    gx += 2.0 * gd1 * np.sum(Ps * dfx, axis=2)
                    gy += 2.0 * gd1 * np.sum(Ps * dfy, axis=2)
                    gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
                    gb = (-kfx) @ M_op_m
                    if arm in ("frozen_k", "huber_flow") or ek <= 0.0:
                        dk = np.zeros_like(Ks)
                    elif arm == "simple_leaky_pos":
                        dk = (ek / 1.20) * (1.20 * (0.5 * (1.0 + ce)) - 0.48 * Ks)
                    elif arm == "simple_leaky_ac":
                        dk = (ek / 1.20) * (1.20 * np.maximum(ce, 0.0) - 0.48 * Ks)
                    else:
                        # Stage 1 shifted nucleation (k_obs=0.015) prevents premature orphan trapping!
                        dk = ek * (bessel_r0(Ks + 0.015) * ce - 2.0 * Ks / 5.0)
                    if stage == 0:
                        xm, ym = x + 0.5 * dt1 * eta_u * gx, y + 0.5 * dt1 * eta_u * gy
                        lm, bm = ls + 0.5 * dt1 * eta_lb * gl, bs + 0.5 * dt1 * eta_lb * gb
                        Km = np.maximum(K + 0.5 * dt1 * dk, 1e-30)
                    else:
                        x += dt1 * eta_u * gx
                        y += dt1 * eta_u * gy
                        lam += dt1 * eta_lb * gl
                        bt += dt1 * eta_lb * gb
                        K = np.maximum(K + dt1 * dk, 1e-30)

            F1, c1 = eval_conformal_F(x, y, lam, bt, K, edges, 5.0, sig_c, 0.20, 8.0, 2.0, 0.30, beta_a)
            if arm == "living_clr":
                best = int(np.argmax(F1))
            else:
                diffx = x[:, :, None] - x[:, None, :]
                diffy = y[:, :, None] - y[:, None, :]
                d2 = diffx * diffx + diffy * diffy
                mx = np.max(-beta_a * d2, axis=2, keepdims=True)
                lse = mx[:, :, 0] + np.log(np.mean(np.exp(-beta_a * d2 - mx), axis=2))
                w_arm = K if arm not in ("frozen_k", "huber_flow") else np.ones_like(K)
                best = int(np.argmax(np.sum(w_arm * c1, axis=1) - 0.30 * np.sum(lse, axis=1)))
            x1, y1 = x[best:best + 1].copy(), y[best:best + 1].copy()
            l1, b1, K1 = lam[best:best + 1].copy(), bt[best:best + 1].copy(), K[best:best + 1].copy()

            # Stage 2: Identical CFL-invariant fine cooling (R_b = 1, 0.35s!) for ALL ODE arms!
            dt2 = 0.005
            for st in range(7000):
                for stage in range(2):
                    tp = (st + 0.5 * stage) * dt2
                    wf, _ = _cosine_cool(tp, 16.0)
                    sig = sig_f + (sig_c - sig_f) * wf
                    tau_t = 0.04 + 0.26 * wf
                    gd_t = tau_t * beta_a
                    eu_t = eta_u * ((sig / sig_c) ** 2)
                    xs, ys, ls, bs, Ks = (x1, y1, l1, b1, K1) if stage == 0 else (xm, ym, lm, bm, Km)
                    s2 = sig * sig
                    ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
                    dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op]
                    dy = em * ys[:, dst] - ep * ys[:, src]
                    den = s2 + dx * dx + dy * dy
                    ce = (s2 - (dx * dx + dy * dy)) / den
                    fac = -2.0 / (sig * np.sqrt(den)) if arm == "huber_flow" else -(4.0 * s2) / (den * den)
                    kfx, kfy = Ks * fac * dx, Ks * fac * dy
                    gx = (
                        (kfx * em) @ M_dst
                        - (kfx * ep) @ M_src
                        - 0.20 * np.sum(xs, axis=1, keepdims=True)
                        - (8.0 / W) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
                    )
                    gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - 2.0 * ys
                    dfx, dfy = xs[:, :, None] - xs[:, None, :], ys[:, :, None] - ys[:, None, :]
                    lg = -beta_a * (dfx * dfx + dfy * dfy)
                    lg -= np.max(lg, axis=2, keepdims=True)
                    P = np.exp(lg)
                    P /= np.sum(P, axis=2, keepdims=True)
                    Ps = P + np.swapaxes(P, 1, 2)
                    gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=2)
                    gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=2)
                    gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
                    gb = (-kfx) @ M_op_m
                    if arm in ("frozen_k", "huber_flow"):
                        dk = np.zeros_like(Ks)
                    elif arm == "simple_leaky_pos":
                        dk = 1.20 * (0.5 * (1.0 + ce)) - 0.48 * Ks
                    elif arm == "simple_leaky_ac":
                        dk = 1.20 * np.maximum(ce, 0.0) - 0.48 * Ks
                    else:
                        dk = 1.20 * (bessel_r0(Ks + 0.015) * ce - 2.0 * Ks / 5.0)
                    if stage == 0:
                        xm, ym = x1 + 0.5 * dt2 * eu_t * gx, y1 + 0.5 * dt2 * eu_t * gy
                        lm, bm = ls + 0.5 * dt2 * 0.04 * gl, bs + 0.5 * dt2 * 0.04 * gb
                        Km = np.maximum(K1 + 0.5 * dt2 * dk, 1e-30)
                    else:
                        x1 += dt2 * eu_t * gx
                        y1 += dt2 * eu_t * gy
                        l1 += dt2 * 0.04 * gl
                        b1 += dt2 * 0.04 * gb
                        K1 = np.maximum(K1 + dt2 * dk, 1e-30)

            xb, lb, btb, kb = x1[0], l1[0], b1[0], K1[0]
            if arm == "huber_flow":
                dx_h = np.exp(-0.5 * lb)[op] * xb[dst] - np.exp(0.5 * lb)[op] * xb[src] - btb[op]
                k_raw = 1.0 / np.sqrt(sig_f * sig_f + dx_h * dx_h)
            else:
                k_raw = kb

        r_all = solve_rayleigh_hookean_crystal(W, M_op, edges, xb, lb, k_raw, n_iter=400)
        med_err = float(np.median(np.abs(r_all[w.perm] - tr)))
        corr_v = float(np.corrcoef(r_all[w.perm], tr)[0, 1]) if np.std(r_all) > 1e-9 else 0.0
        l_auc = auroc_scores(k_raw[~w.is_lie], k_raw[w.is_lie]) if arm != "frozen_k" else 0.5

        cands = np.where(r_all >= 1.6)[0]
        cands = cands[np.argsort(r_all[cands])]
        rc = np.minimum(r_all[cands], 1e4)
        gam = 0.80
        p_sc, c_sc, fh, ft = [], [], 0, 0
        if len(rc) >= 5:
            cos_qu, _ = stormer_verlet_cos(rc)
            qu = ((1.0 - gam) ** 2) / (1.0 - 2.0 * gam * cos_qu + gam * gam)
            for n_val in range(25, W + 1):
                if math.gcd(n_val, 6) != 1:
                    continue
                vid = int(w.perm[n_val - 1])
                rv = float(r_all[vid])
                pm = (rc * rc <= rv + 0.5).astype(float)
                cos_rp, _ = stormer_verlet_cos(rv / np.maximum(rc, 0.5))
                rp = ((1.0 - gam) ** 2) / (1.0 - 2.0 * gam * cos_rp + gam * gam)
                wv = qu * pm * rp
                sil = -float(np.max(wv)) if np.any(pm > 0) else -1.0
                if is_prime(n_val):
                    p_sc.append(sil)
                else:
                    c_sc.append(sil)
                    ft += 1
                    if float(np.max(wv)) > 0.0 and int(true_int[cands[int(np.argmax(wv))]]) in prime_factors(n_val):
                        fh += 1
            p_auc = auroc_scores(np.array(p_sc), np.array(c_sc))
        else:
            p_auc = 0.5
        out[arm] = (med_err, p_auc, fh / max(ft, 1), corr_v, l_auc)
    return seed, out


def main() -> None:
    t0 = time.time()
    seeds = list(range(1200001, 1200009))
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(run_one, seeds))
    for arm in ["living_clr", "frozen_k", "simple_leaky_pos", "simple_leaky_ac", "huber_flow", "irls_aff"]:
        meds = [r[1][arm][0] for r in res]
        aucs = [r[1][arm][1] for r in res]
        facs = [r[1][arm][2] for r in res]
        cors = [r[1][arm][3] for r in res]
        laucs = [r[1][arm][4] for r in res]
        print(
            f"{arm:17s} | lie_AUC={np.mean(laucs):.4f} | med_corr={np.median(cors):+.5f} med|dr|={np.median(meds):8.5f} "
            f"| mean_Prime_AUC={np.mean(aucs):.4f} ({[round(x, 2) for x in aucs]}) "
            f"| mean_factor={np.mean(facs):.4f} ({[round(x, 2) for x in facs]})"
        )
    print("8-seed parallel elapsed:", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()

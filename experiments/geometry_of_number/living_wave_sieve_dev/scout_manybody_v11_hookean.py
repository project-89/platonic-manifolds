"""DEV 8-Seed Parallel Verification (v11): Zero-Threshold Raw-K Hookean Harmonic Crystal + Symplectic Wave-Sieve.

Stage 1: Many-body 2D Conformal SL(2,R) + living bond evolution (dt=0.010, steps=6000, R_b=6, tau=0.30).
Stage 2: Pure zero-threshold Hookean spring equilibrium H_harm(x, b_add; K_raw) = 1/2 sum_{e in add} K_e (x_dst - x_src - b_op)^2
         + 1/2 sum_{e in mult} K_e (x_dst - m_op x_src)^2 using ALL E edges weighted by their RAW continuous K_e
         (ZERO hard thresholds on K_e, ZERO labels!). Scale normalized by smallest positive additive translation b_min = 1.
Stage 3: Multi-step Stormer-Verlet Symplectic Wave-Sieve (q'' + (2*pi/r_a)^2 q = 0) on unseen coprime-to-6 integers in [25..56].
"""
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


def solve_raw_hookean_crystal(
    W: int,
    M_op: int,
    edges: np.ndarray,
    x_stage1: np.ndarray,
    lam_stage1: np.ndarray,
    bt_stage1: np.ndarray,
    K_raw: np.ndarray,
) -> np.ndarray:
    """Zero-threshold Hookean spring equilibrium using ALL raw continuous bond stiffnesses K_raw >= 0!

    1) Identify each operator channel's raw continuous scale factor a_o = exp(lam_o) and raw displacement
       from Stage 1: channels with |a_o - 1| > 0.35 act as dilation springs (x_dst - a_o_eff x_src)^2
       (pinning the multiplicative zero origin!), while channels with |a_o - 1| <= 0.35 act as translation
       springs (x_dst - x_src - d_o)^2 with free translation step d_o co-minimizing H_harm(x, d; K_raw)
       subject to unit scale sum_{o in add} d_o^2 = C (then normalized by min_{o in add} |d_o| = 1).
    """
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    w_e = np.maximum(np.asarray(K_raw, dtype=np.float64), 0.0)

    # Orient Stage-1 coordinates away from Stage-1 multiplicative fixed point so positive integers > 0
    b_phys = np.exp(0.5 * lam_stage1) * bt_stage1
    mult_ops = [o for o in range(M_op) if abs(math.exp(float(lam_stage1[o])) - 1.0) > 0.35]
    add_ops = [o for o in range(M_op) if o not in mult_ops]

    if not add_ops or not mult_ops:
        # Degenerate scale collapse fallback: affine normalize Stage-1 x directly
        s_step = max(float(np.median(np.diff(np.sort(x_stage1)))), 1e-6)
        return (x_stage1 - float(np.min(x_stage1))) / s_step + 1.0

    # Estimate continuous dilation slope m_o on each mult op using ALL edges weighted by raw K_raw (zero threshold!)
    m_slopes: dict[int, float] = {}
    for o in mult_ops:
        m = op == o
        wm = w_e[m]
        ws = float(np.sum(wm))
        if ws > 1e-12:
            xs_m, xd_m = x_stage1[src[m]], x_stage1[dst[m]]
            ms = float(np.sum(wm * xs_m) / ws)
            md = float(np.sum(wm * xd_m) / ws)
            vs = float(np.sum(wm * ((xs_m - ms) ** 2)) / ws)
            sl = float(np.sum(wm * (xs_m - ms) * (xd_m - md)) / max(ws * vs, 1e-12)) if vs > 1e-12 else math.exp(float(lam_stage1[o]))
        else:
            sl = math.exp(float(lam_stage1[o]))
        m_slopes[o] = max(sl, 1.05)

    # Co-minimize 1/2 sum_{e in add} K_e (x_dst - x_src - d_a)^2 + 1/2 sum_{e in mult} K_e (x_dst - m_o x_src)^2
    # over BOTH (x, d_add) AND continuous dilation factors m_o via 12 exact alternating quadratic steps (zero rounding, zero thresholds!)
    n_add = len(add_ops)
    add_idx = {o: i for i, o in enumerate(add_ops)}
    dim = W + n_add
    H_add = np.zeros((dim, dim), dtype=np.float64)

    u0_s1 = float(np.median([-b_phys[o] / (math.exp(float(lam_stage1[o])) - 1.0) for o in mult_ops]))
    sgn = 1.0 if float(np.median(x_stage1 - u0_s1)) >= 0.0 else -1.0
    xo_s1 = sgn * x_stage1
    d_init = np.zeros(n_add, dtype=np.float64)
    for o, ai in add_idx.items():
        m = op == o
        wm = w_e[m]
        d_init[ai] = float(np.sum(wm * (xo_s1[dst[m]] - xo_s1[src[m]])) / max(float(np.sum(wm)), 1e-12))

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

    c_vec = np.zeros(dim, dtype=np.float64)
    for ai in range(n_add):
        c_vec[W + ai] = 1.0 if d_init[ai] >= 0.0 else -1.0

    x_eq = xo_s1.copy()
    d_eq = np.abs(d_init).copy()
    for _it in range(15):
        H = H_add.copy()
        for o in mult_ops:
            mo = m_slopes[o]
            m = op == o
            us, vs_i, kms = src[m], dst[m], w_e[m]
            np.add.at(H, (vs_i, vs_i), kms)
            np.add.at(H, (us, us), kms * (mo * mo))
            np.add.at(H, (vs_i, us), -kms * mo)
            np.add.at(H, (us, vs_i), -kms * mo)
        z = np.linalg.solve(H + 1e-9 * np.eye(dim, dtype=np.float64), c_vec)
        x_eq = z[:W]
        d_eq = np.abs(z[W:])
        if float(np.median(x_eq)) < 0.0:
            x_eq = -x_eq
        for o in mult_ops:
            m = op == o
            wm = w_e[m]
            xs_m, xd_m = x_eq[src[m]], x_eq[dst[m]]
            denom_m = float(np.sum(wm * xs_m * xs_m))
            if denom_m > 1e-12:
                m_slopes[o] = max(float(np.sum(wm * xs_m * xd_m) / denom_m), 1.05)

    pos_d = d_eq[d_eq > 1e-6]
    unit_d = float(np.min(pos_d)) if len(pos_d) > 0 else 1.0
    return x_eq / unit_d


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
    sig_c = 0.085 * sr
    beta_a = 350.0 / (sr * sr)
    gd_a = 0.12 * beta_a
    dt = 0.006
    steps = 12000  # T = 72.0: [0..32] cool sigma (CLR off so zero premature orphan detachment!), [32..42] ramp CLR (eta_k=1.20, r=5.0 -> decay rate 0.48 -> exp(-14.4)=5e-7!), [42..72] autonomous!
    eta_u = 0.10 * (30.0 / W)
    eta_lb = 0.12
    tr = np.arange(1, W + 1, dtype=np.float64)
    true_int = np.empty(W, dtype=int)
    for idx, vid in enumerate(w.perm):
        true_int[vid] = idx + 1

    out: dict = {}
    for arm in ["living_clr", "frozen_k", "simple_leaky_pos", "simple_leaky_ac", "huber_flow", "irls_aff"]:
        if arm == "irls_aff":
            xb, lb, btb, kb = settle_manybody_conformal({"W": W, "edges": edges, "M_op": M_op}, "irls_aff", seed)
            k_raw = kb
        else:
            rng = np.random.default_rng(seed)
            R_b = 8
            x, y, lam, bt = init_conformal_state(rng, R_b, W, M_op)
            K = np.full((R_b, E), 0.40, dtype=np.float64)
            for st in range(steps):
                for stage in range(2):
                    tp = (st + 0.5 * stage) * dt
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
                    gx += 2.0 * gd_a * np.sum(Ps * dfx, axis=2)
                    gy += 2.0 * gd_a * np.sum(Ps * dfy, axis=2)
                    gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
                    gb = (-kfx) @ M_op_m
                    if arm in ("frozen_k", "huber_flow") or ek <= 0.0:
                        dk = np.zeros_like(Ks)
                    elif arm == "simple_leaky_pos":
                        # Matched decay rate 0.48 (= 2 * 1.20 / 5.0)!
                        dk = 1.20 * (0.5 * (1.0 + ce)) - 0.48 * (ek / 1.20) * Ks
                    elif arm == "simple_leaky_ac":
                        dk = 1.20 * np.maximum(ce, 0.0) - 0.48 * (ek / 1.20) * Ks
                    else:
                        dk = ek * (bessel_r0(Ks) * ce - 2.0 * Ks / 5.0)
                    if stage == 0:
                        xm, ym = x + 0.5 * dt * eta_u * gx, y + 0.5 * dt * eta_u * gy
                        lm, bm = ls + 0.5 * dt * eta_lb * gl, bs + 0.5 * dt * eta_lb * gb
                        Km = np.maximum(K + 0.5 * dt * dk, 1e-30)
                    else:
                        x = x + dt * eta_u * gx
                        y = y + dt * eta_u * gy
                        lam = lam + dt * eta_lb * gl
                        bt = bt + dt * eta_lb * gb
                        K = np.maximum(K + dt * dk, 1e-30)
            F_fin, c_fin = eval_conformal_F(x, y, lam, bt, K, edges, 5.0, sig_c, 0.20, 8.0, 2.0, 0.12, beta_a)
            if arm == "living_clr":
                best = int(np.argmax(F_fin))
            else:
                diffx = x[:, :, None] - x[:, None, :]
                diffy = y[:, :, None] - y[:, None, :]
                d2 = diffx * diffx + diffy * diffy
                mx = np.max(-beta_a * d2, axis=2, keepdims=True)
                lse = mx[:, :, 0] + np.log(np.mean(np.exp(-beta_a * d2 - mx), axis=2))
                w_arm = K if arm not in ("frozen_k", "huber_flow") else np.ones_like(K)
                best = int(np.argmax(np.sum(w_arm * c_fin, axis=1) - 0.12 * np.sum(lse, axis=1)))
            xb, lb, btb, kb, cb = x[best], lam[best], bt[best], K[best], c_fin[best]
            # Give huber_flow its own natural effective Huber weights 1 / sqrt(s2 + dx^2) so it isn't forced to uniform K=0.40!
            if arm == "huber_flow":
                dx_h = np.exp(-0.5 * lb)[op] * xb[dst] - np.exp(0.5 * lb)[op] * xb[src] - btb[op]
                k_raw = 1.0 / np.sqrt(sig_c * sig_c + dx_h * dx_h)
            else:
                k_raw = kb

        r_all = solve_raw_hookean_crystal(W, M_op, edges, xb, lb, btb, k_raw)
        med_err = float(np.median(np.abs(r_all[w.perm] - tr)))
        corr_v = float(np.corrcoef(r_all[w.perm], tr)[0, 1]) if np.std(r_all) > 1e-9 else 0.0
        l_auc = auroc_scores(k_raw[~w.is_lie], k_raw[w.is_lie]) if arm != "frozen_k" else 0.5

        cands = np.where(r_all >= 1.6)[0]
        cands = cands[np.argsort(r_all[cands])]
        rc = np.minimum(r_all[cands], 1e4)
        gam = 0.88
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
                sil = -float(np.max(wv)) if np.any(pm > 0) else 0.0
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
            f"{arm:17s} | lie_AUC={np.mean(laucs):.4f} | med_corr={np.median(cors):+.5f} med|dr|={np.median(meds):7.4f} "
            f"| mean_Prime_AUC={np.mean(aucs):.4f} ({[round(x, 2) for x in aucs]}) "
            f"| mean_factor={np.mean(facs):.4f} ({[round(x, 2) for x in facs]})"
        )
    print("8-seed parallel elapsed:", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()

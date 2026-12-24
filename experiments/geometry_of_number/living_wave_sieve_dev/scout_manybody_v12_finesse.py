"""DEV 8-Seed Parallel Verification (v12): Steady tau=0.30 Conformal Crystal + Finesse-Matched (gamma=0.65) Sqrt-Cone Symplectic Wave-Sieve."""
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
    tau_a = 0.30
    beta_a = 350.0 / (sr * sr)
    gd_a = tau_a * beta_a
    dt = 0.005
    steps = 13000  # T = 65.0 at steady tau = 0.30 (exact task-6324 regime where med|dr| = 0.09..0.22!)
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
            _, c_fin_i = eval_conformal_F(
                xb[None, :], np.zeros((1, W)), lb[None, :], btb[None, :], kb[None, :],
                edges, 5.4, sig_c, 0.20, 8.0, 2.0, tau_a, beta_a,
            )
            cb = c_fin_i[0]
        else:
            rng = np.random.default_rng(seed)
            R_b = 8
            x, y, lam, bt = init_conformal_state(rng, R_b, W, M_op)
            K = np.full((R_b, E), 0.40, dtype=np.float64)
            for st in range(steps):
                for stage in range(2):
                    tp = (st + 0.5 * stage) * dt
                    wc, _ = _cosine_cool(tp, 35.0)
                    sig = sig_c + (1.40 - sig_c) * wc
                    ramp = 0.0 if tp < 24.0 else min(1.0, (tp - 24.0) / 18.0)
                    ek = 0.25 * (0.01 + 0.99 * ramp)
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
                    if arm in ("frozen_k", "huber_flow"):
                        dk = np.zeros_like(Ks)
                    elif arm == "simple_leaky_pos":
                        dk = ek * (0.5 * (1.0 + ce) - Ks / 1.2)
                    elif arm == "simple_leaky_ac":
                        dk = ek * (np.maximum(ce, 0.0) - Ks / 1.2)
                    else:
                        dk = ek * (bessel_r0(Ks) * ce - 2.0 * Ks / 5.4)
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
            F_fin, c_fin = eval_conformal_F(x, y, lam, bt, K, edges, 5.4, sig_c, 0.20, 8.0, 2.0, tau_a, beta_a)
            if arm == "living_clr":
                best = int(np.argmax(F_fin))
            else:
                diffx = x[:, :, None] - x[:, None, :]
                diffy = y[:, :, None] - y[:, None, :]
                d2 = diffx * diffx + diffy * diffy
                mx = np.max(-beta_a * d2, axis=2, keepdims=True)
                lse = mx[:, :, 0] + np.log(np.mean(np.exp(-beta_a * d2 - mx), axis=2))
                w_arm = K if arm not in ("frozen_k", "huber_flow") else np.ones_like(K)
                best = int(np.argmax(np.sum(w_arm * c_fin, axis=1) - tau_a * np.sum(lse, axis=1)))
            xb, lb, btb, kb, cb = x[best], lam[best], bt[best], K[best], c_fin[best]

        we = kb if arm not in ("frozen_k", "huber_flow") else np.maximum(cb, 0.0)
        mult_info, adds = [], []
        for o in range(M_op):
            mask = (op == o) & (we > 0.5 * float(np.max(we[op == o]) + 1e-12))
            if np.sum(mask) >= 3:
                xs_m, xd_m, wm = xb[src[mask]], xb[dst[mask]], we[mask]
                ws = float(np.sum(wm))
                ms = float(np.sum(wm * xs_m) / ws)
                md = float(np.sum(wm * xd_m) / ws)
                vs = float(np.sum(wm * ((xs_m - ms) ** 2)) / ws)
                sl = float(np.sum(wm * (xs_m - ms) * (xd_m - md)) / max(ws * vs, 1e-12)) if vs > 1e-12 else math.exp(float(lb[o]))
            else:
                sl = math.exp(float(lb[o]))
            if abs(sl - 1.0) > 0.35:
                mult_info.append((o, sl, mask))
            else:
                adds.append((o, mask))

        if mult_info:
            u0_ests = []
            for o, sl, mask in mult_info:
                if np.sum(mask) >= 2 and abs(sl - 1.0) > 0.2:
                    xs_m, xd_m, wm = xb[src[mask]], xb[dst[mask]], we[mask]
                    ws = float(np.sum(wm))
                    ms, md = float(np.sum(wm * xs_m) / ws), float(np.sum(wm * xd_m) / ws)
                    u0_ests.append((md - sl * ms) / (1.0 - sl))
            u0_raw = float(np.median(u0_ests)) if u0_ests else float(np.min(xb))
        else:
            u0_raw = float(np.min(xb))

        sgn = 1.0 if float(np.median(xb - u0_raw)) >= 0.0 else -1.0
        xo = sgn * xb
        u0_list = []
        for o, sl, mask in mult_info:
            mo = max(2, int(round(abs(sl))))
            if np.any(mask):
                u0_list.extend(((mo * xo[src[mask]] - xo[dst[mask]]) / float(mo - 1)).tolist())
        u0_ref = float(np.median(u0_list)) if u0_list else sgn * u0_raw

        op_steps = []
        for o, mask in adds:
            if np.any(mask):
                med_st = float(np.median(np.abs(xo[dst[mask]] - xo[src[mask]])))
                if med_st > 1e-5:
                    op_steps.append((med_st, o, mask))
        if op_steps:
            op_steps.sort()
            s_min = op_steps[0][0]
            s_ests = []
            for med_st, o, mask in op_steps:
                ko = max(1, int(round(med_st / s_min)))
                s_ests.extend((np.abs(xo[dst[mask]] - xo[src[mask]]) / float(ko)).tolist())
            dx_u = max(float(np.median(s_ests)), 1e-6)
        else:
            dx_u = max(float(np.median(np.diff(np.sort(xo)))), 1e-6)

        r_all = (xo - u0_ref) / dx_u
        med_err = float(np.median(np.abs(r_all[w.perm] - tr)))
        corr_v = float(np.corrcoef(r_all[w.perm], tr)[0, 1]) if np.std(r_all) > 1e-9 else 0.0
        l_auc = auroc_scores(we[~w.is_lie], we[w.is_lie]) if arm != "frozen_k" else 0.5

        cands = np.where(r_all >= 1.6)[0]
        cands = cands[np.argsort(r_all[cands])]
        rc = np.minimum(r_all[cands], 1e4)
        gam = 0.65  # Physical cavity mirror reflectivity matched to 1/7 = 0.143 cycle sqrt-cone prime gap!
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

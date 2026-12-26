"""DEV diagnostic scout v3 (strictly DEV_SEEDS + 10000 for W=68 and DEV_SEEDS for W=56):
1. Checks on W=68 (DEV_SEEDS + 10000) whether the 2/24 R-J8 `n_mult < 2` misses come from unweighted
   `argmax(F1)` discarding valid `n_mult == 2` replicates in the batch (`max_mult_in_batch == 2`),
   and tests CLR-synchronized channel-balance ramp (`w_op(t) = 1 + ramp_k(t) * ((mean(N)/N)^alpha - 1)`,
   constant throughout late Stage 1 and ALL of Stage 2 so `work_auto == 0.0`!).
2. Tests Stage-2 lever-arm warp capture (`lam_cap(W) = lam_cap_0 * (56/W)^2`) WITHOUT hot-phase lie
   amplification to check that `tail(>2)` boundary detachments stay low while `+1` slips drop from 7/24 to <= 1-2/24!
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.warp_gated_wave_sieve.physics import (
    WarpGatedWaveCrystalParams,
    bessel_r0,
    cosine_cool,
    eval_log_dirichlet_chi2_sieve,
    init_conformal_batch,
    mu_gate,
    shifted_clr_cost,
    warp_capture_gate,
)
from experiments.geometry_of_number.warp_gated_wave_sieve.worlds import (
    DEV_SEEDS,
    make_manybody_anonymous_world,
)


def _sub_seed(seed: int, gate: str, tag: str) -> int:
    digest = hashlib.sha256(f"RJ9DEV:{gate}:{seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def run_clr_synced_balanced_crystal(
    W: int,
    M_op: int,
    edges: np.ndarray,
    ode_seed: int,
    cap_power: float = 0.85,
    lam_cap_0: float = 0.00038,
    params: WarpGatedWaveCrystalParams = WarpGatedWaveCrystalParams(),
) -> Tuple[np.ndarray, float, float, int, int]:
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale_base = (np.mean(N_op) / N_op) ** params.deg_power

    # Target post-pruning channel-balanced potential weight w_target = (mean(N_op) / N_op) ** cap_power
    w_target_op = (np.mean(N_op) / N_op) ** cap_power
    w_target_edge = w_target_op[op]

    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u = params.eta_u_base * (30.0 / float(W))

    scale_w = float(W) / 56.0 if W > 56 else 1.0
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    tau_f_w = params.tau_fine * (scale_w ** 0.5)
    r_batch = params.r_batch if W <= 56 else max(48, params.r_batch)
    t_cool1 = params.t_cool1 * (scale_w ** 1.5)
    t_k_start1 = params.t_k_start1 * (scale_w ** 1.5)
    t_k_span1 = params.t_k_span1 * scale_w
    steps_s1 = int(round(params.steps_stage1 * (scale_w ** 1.5)))

    rng = np.random.default_rng(ode_seed)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0, dtype=np.float64)

    dt1 = params.dt_stage1
    gd1 = tau_c_w * beta_a
    # Note: wait 0.5 * t_k_span1 after CLR turns on so lies starve BEFORE w_op ramps from 1 -> w_target!
    t_w_start1 = t_k_start1 + 0.6 * t_k_span1
    t_w_span1 = t_k_span1

    for st in range(steps_s1):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, t_cool1)
            sig = sig_c + (params.sigma_hot - sig_c) * wc
            elb_base = min(params.eta_lb_coarse, params.eta_lb_stage1_cold * ((sig / sig_c) ** 2))
            ek = 0.0 if tp < t_k_start1 else params.eta_k * min(1.0, (tp - t_k_start1) / t_k_span1)
            rw_s = 0.0 if tp <= t_w_start1 else (1.0 - cosine_cool(tp - t_w_start1, t_w_span1)[0])
            w_op_now = 1.0 + rw_s * (w_target_op - 1.0)
            w_edge_now = (1.0 + rw_s * (w_target_edge - 1.0))[None, :]
            # Compensate (lam, bt) mobility by 1 / w_op_now so operator step size stays identical and stable!
            elb_vec = ((elb_base * deg_scale_base) / w_op_now)[None, :]

            xs, ys, ls, bs, Ks = (x, y, lam, bt, K) if stage == 0 else (xm, ym, lm, bm, Km)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
            dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op]
            dy = em * ys[:, dst] - ep * ys[:, src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            wk = w_edge_now * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
            gx = (
                (kfx * em) @ M_dst
                - (kfx * ep) @ M_src
                - params.g1 * np.sum(xs, axis=1, keepdims=True)
                - (params.gv / float(W)) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
            )
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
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
            dk = np.zeros_like(Ks) if ek <= 0.0 else ek * (bessel_r0(Ks + params.k_obs) * ce - 2.0 * Ks / params.r_e)
            if stage == 0:
                xm, ym = x + 0.5 * dt1 * eta_u * gx, y + 0.5 * dt1 * eta_u * gy
                lm, bm = ls + 0.5 * dt1 * elb_vec * gl, bs + 0.5 * dt1 * elb_vec * gb
                Km = np.maximum(K + 0.5 * dt1 * dk, 1e-30)
            else:
                x, y = x + dt1 * eta_u * gx, y + dt1 * eta_u * gy
                lam, bt = lam + dt1 * elb_vec * gl, bt + dt1 * elb_vec * gb
                K = np.maximum(K + dt1 * dk, 1e-30)

    s2 = sig_c * sig_c
    ep, em = np.exp(0.5 * lam)[:, op], np.exp(-0.5 * lam)[:, op]
    dx = em * x[:, dst] - ep * x[:, src] - bt[:, op]
    dy = em * y[:, dst] - ep * y[:, src]
    d2 = dx * dx + dy * dy
    c1 = (s2 - d2) / (s2 + d2)
    diffx = x[:, :, None] - x[:, None, :]
    diffy = y[:, :, None] - y[:, None, :]
    dist2 = diffx * diffx + diffy * diffy
    mx = np.max(-beta_a * dist2, axis=2, keepdims=True)
    sum_lse = np.sum(mx[:, :, 0] + np.log(np.mean(np.exp(-beta_a * dist2 - mx), axis=2)), axis=1)

    F1_bal = (
        np.sum(w_target_edge[None, :] * (K * c1 - shifted_clr_cost(K, params.r_e, params.k_obs)), axis=1)
        - 0.5 * params.g1 * (np.sum(x, axis=1) ** 2)
        - 0.25 * params.gv * ((np.mean(x * x, axis=1) - 1.0) ** 2)
        - 0.5 * params.gy * np.sum(y * y, axis=1)
        - tau_c_w * sum_lse
    )
    F1_unbal = (
        np.sum(K * c1 - shifted_clr_cost(K, params.r_e, params.k_obs), axis=1)
        - 0.5 * params.g1 * (np.sum(x, axis=1) ** 2)
        - 0.25 * params.gv * ((np.mean(x * x, axis=1) - 1.0) ** 2)
        - 0.5 * params.gy * np.sum(y * y, axis=1)
        - tau_c_w * sum_lse
    )
    n_mult_all = np.sum(np.exp(lam) > 1.35, axis=1)
    best = int(np.argmax(F1_bal))
    best_un = int(np.argmax(F1_unbal))

    xb, yb, lb, bb, Kb = x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()

    # Stage 2: Exact constant w_target_edge (0 external work!), lever-arm lam_cap(W) = lam_cap_0 * (56/W)^2
    lam_cap_w = lam_cap_0 * ((56.0 / float(W)) ** 2)
    elb_s2_scale = deg_scale_base / w_target_op

    k_mean_op = (Kb @ M_op_m) / N_op
    act_add = (np.abs(lb) < 0.25) & (k_mean_op > 0.25)
    if not np.any(act_add):
        act_add = np.abs(lb) < 0.30
    if np.any(act_add) and float(np.median(bb[act_add])) < 0.0:
        xb, bb = -xb, -bb

    pos_add = np.abs(bb[act_add])
    pos_add = pos_add[pos_add > 0.25 * (1.5 / float(W))]
    s_unit = float(np.min(pos_add)) if len(pos_add) > 0 else (2.0 / float(W))
    kw = (2.0 * math.pi) / s_unit
    s0_sq = (1.25 * s_unit) ** 2

    act_mult = (lb >= 0.35) & (k_mean_op > 0.20)
    if np.any(act_mult):
        sh_m = -2.0 * np.sinh(0.5 * lb[act_mult])
        uw = float(np.median(bb[act_mult] / sh_m))
    else:
        uw = float(np.min(xb) - s_unit)

    Kw = np.full(W, params.kw_bond_init, dtype=np.float64)
    t_cool2 = params.t_cool2 * (scale_w ** 1.25)
    t_tot2 = (36.0 if W > 56 else 31.0) * (scale_w ** 1.5)
    steps_s2 = int(round(t_tot2 / params.dt_stage2))
    dt2 = params.dt_stage2

    for st in range(steps_s2):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, t_cool2)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = tau_f_w + (tau_c_w - tau_f_w) * wf
            gd_t = tau_t * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u * sc2
            elb_vec = (params.eta_lb_fine * sc2) * elb_s2_scale

            xs, ys, ls, bs, Ks, kws, uws, Kws = (
                (xb, yb, lb, bb, Kb, kw, uw, Kw) if stage == 0 else (xm, ym, lm, bm, Km, kwm, uwm, Kwm)
            )
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx = em * xs[dst] - ep * xs[src] - bs[op]
            dy = em * ys[dst] - ep * ys[src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            wk = w_target_edge * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
            gx = (
                (kfx * em) @ M_dst
                - (kfx * ep) @ M_src
                - params.g1 * float(np.sum(xs))
                - (params.gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            )
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy)
            lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg)
            P /= np.sum(P, axis=1, keepdims=True)
            Ps = P + P.T
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=1)
            gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m

            ph_w = kws * (xs - uws)
            sin_pw = np.sin(ph_w)
            cos_pw = np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls, lam_gate=params.lam_gate)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l
            dd_coeff = -0.5 * (em_l + ep_l)
            delta0 = d_coeff * uws - bs
            w_loc = s0_sq / (s0_sq + bs * bs)
            dw_loc = -(2.0 * s0_sq * bs) / ((s0_sq + bs * bs) ** 2)
            cos_kb = np.cos(kws * bs)
            sin_kb = np.sin(kws * bs)

            G_cap, _, dG_dl = warp_capture_gate(ls, params.lam_gate, lam_cap_w)
            one_plus_m = 0.5 * (3.0 + cos_pw)
            cw_vec = G_cap * one_plus_m - 1.0
            sw_sum = float(np.sum(Kws * one_plus_m))
            kw_mean = float(np.mean(Kws))
            euw_t = params.eta_uw_init / (1.0 + params.eta_uw_damp * (kw_mean * kw_mean))

            gx += -0.5 * params.g_sw * G_cap * Kws * kws * sin_pw
            gl += (
                params.g_sw * sw_sum * dG_dl
                - dmu_v * (params.g_flat + params.g_step * w_loc * cos_kb)
                - 0.5 * params.g_orig * dmu_v * (delta0 * delta0)
                - params.g_orig * mu_v * delta0 * (dd_coeff * uws)
            )
            gb += params.g_step * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + params.g_orig * mu_v * delta0
            g_kw = -0.5 * params.g_sw * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw)) - params.g_step * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
            g_uw = 0.5 * params.g_sw * G_cap * float(np.sum(Kws * kws * sin_pw)) - params.g_orig * float(np.sum(mu_v * delta0 * d_coeff))

            dk = params.eta_k * (bessel_r0(Ks + params.k_obs) * ce - 2.0 * Ks / params.r_e)
            dkw = params.eta_k * (bessel_r0(Kws + params.k_obs) * cw_vec - 2.0 * Kws / params.r_w)

            if stage == 0:
                xm, ym = xb + 0.5 * dt2 * eu_t * gx, yb + 0.5 * dt2 * eu_t * gy
                lm, bm = lb + 0.5 * dt2 * elb_vec * gl, bb + 0.5 * dt2 * elb_vec * gb
                Km = np.maximum(Kb + 0.5 * dt2 * dk, 1e-30)
                kwm = max(kws + 0.5 * dt2 * params.eta_kw * g_kw, 0.5)
                uwm = uws + 0.5 * dt2 * euw_t * g_uw
                Kwm = np.maximum(Kw + 0.5 * dt2 * dkw, 1e-30)
            else:
                xb, yb = xb + dt2 * eu_t * gx, yb + dt2 * eu_t * gy
                lb, bb = lb + dt2 * elb_vec * gl, bb + dt2 * elb_vec * gb
                Kb = np.maximum(Kb + dt2 * dk, 1e-30)
                kw = max(kw + dt2 * params.eta_kw * g_kw, 0.5)
                uw = uw + dt2 * euw_t * g_uw
                Kw = np.maximum(Kw + dt2 * dkw, 1e-30)

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    return r_wave, float(np.sum(np.exp(lb) > 1.35)), float(n_mult_all[best_un]), int(np.max(n_mult_all)), int(np.sum(n_mult_all >= 2))


def _worker(seed: int) -> Dict[str, Any]:
    w56 = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    w68 = make_manybody_anonymous_world(seed + 10000, W=68, frac_lie=0.25, holdout_frac=0.06)

    rw56, m56, un56, mx56, cnt56 = run_clr_synced_balanced_crystal(56, w56.M_op, w56.obs_edges, _sub_seed(seed, "S", "56"))
    sv56 = eval_log_dirichlet_chi2_sieve(rw56, w56.perm, w56.true_int, n_start=25)

    rw68, m68, un68, mx68, cnt68 = run_clr_synced_balanced_crystal(68, w68.M_op, w68.obs_edges, _sub_seed(seed, "S", "68"))
    sv68 = eval_log_dirichlet_chi2_sieve(rw68, w68.perm, w68.true_int, n_start=35)
    # Count upper-tail [54..68] non-detached vertices (|r - n| <= 1.2)
    tr68 = np.arange(1, 69, dtype=np.float64)
    tail_err68 = float(np.max(np.abs(rw68[w68.perm][53:] - tr68[53:])))

    return {
        "seed": seed,
        "m56": m56, "un56": un56, "mx56": mx56, "cnt56": cnt56,
        "auc56": sv56["log_prime_auroc"], "fac56": sv56["log_factor_acc"], "dr56": sv56["med_dr"], "maxdr56": sv56["max_dr"],
        "m68": m68, "un68": un68, "mx68": mx68, "cnt68": cnt68,
        "auc68": sv68["log_prime_auroc"], "fac68": sv68["log_factor_acc"], "dr68": sv68["med_dr"], "maxdr68": sv68["max_dr"],
        "tail_err68": tail_err68,
    }


def main() -> None:
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_worker, DEV_SEEDS))
    print(f"Finished CLR-synced balanced scout in {time.time()-t0:.1f}s")
    print(
        f"W=56: mult2={np.mean([r['m56']>=1.99 for r in rows]):.4f} (unbal_sel={np.mean([r['un56']>=1.99 for r in rows]):.4f}, batch_has2={np.mean([r['mx56']>=2 for r in rows]):.4f}) "
        f"auc={np.mean([r['auc56'] for r in rows]):.4f} (perf={sum(1 for r in rows if r['auc56']>0.9999)}/24) "
        f"fac={np.mean([r['fac56'] for r in rows]):.4f} med_dr={np.median([r['dr56'] for r in rows]):.5f} slips={sum(1 for r in rows if r['dr56']>0.20)}/24"
    )
    print(
        f"W=68: mult2={np.mean([r['m68']>=1.99 for r in rows]):.4f} (unbal_sel={np.mean([r['un68']>=1.99 for r in rows]):.4f}, batch_has2={np.mean([r['mx68']>=2 for r in rows]):.4f}) "
        f"auc={np.mean([r['auc68'] for r in rows]):.4f} (perf={sum(1 for r in rows if r['auc68']>0.9999)}/24) "
        f"fac={np.mean([r['fac68'] for r in rows]):.4f} med_dr={np.median([r['dr68'] for r in rows]):.5f} slips={sum(1 for r in rows if r['dr68']>0.20)}/24 "
        f"tail54_68_det(>1.5)={sum(1 for r in rows if r['tail_err68']>1.5)}/24 maxdr(>2)={sum(1 for r in rows if r['maxdr68']>2.0)}/24"
    )


if __name__ == "__main__":
    main()

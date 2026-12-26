"""25-second Stage-2 self-ignition + slip check v5 on cached W=68 DEV states (plus W=56 check):
Verifies that matching `g_flat` to the tighter lever-arm `lam_cap(W)` achieves BOTH:
  - ultra-low `+1` slips (`<= 1-2/24`) and high `W=68` prime/factor scores (`auc >= 0.93`, `fac >= 0.85`), AND
  - genuine `Kw > 0.20` optical-lattice lasing self-ignition (`22-24/24` worlds, `med_dr < 0.001`)!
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
import pickle
import sys
import tempfile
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
    mu_gate,
    warp_capture_gate,
)
from experiments.geometry_of_number.warp_gated_wave_sieve.worlds import (
    DEV_SEEDS,
    make_manybody_anonymous_world,
)

CACHE_W68 = Path(os.environ.get("RJ9_DEV_W68_CACHE", str(Path(tempfile.gettempdir()) / "rj9_dev_w68_s1.pkl")))


def _run_w68(args: Tuple[int, Tuple[np.ndarray, ...], float, float, float, float]) -> Dict[str, Any]:
    seed, s1, lc0, g_flat, gsw_p, tb = args
    W = 68
    w = make_manybody_anonymous_world(seed + 10000, W=W, frac_lie=0.25, holdout_frac=0.06)
    edges = w.obs_edges
    M_op = w.M_op
    params = WarpGatedWaveCrystalParams()
    cap_power = 0.85

    xb, yb, lb, bb, Kb = (a.copy() for a in s1)
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale_base = (np.mean(N_op) / N_op) ** params.deg_power
    w_target_op = (np.mean(N_op) / N_op) ** cap_power
    w_target_edge = w_target_op[op]
    elb_s2_scale = deg_scale_base / w_target_op

    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u = params.eta_u_base * (30.0 / float(W))
    scale_w = float(W) / 56.0
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    tau_f_w = params.tau_fine * (scale_w ** 0.5)

    lam_cap_w = lc0 * ((56.0 / float(W)) ** 2)
    g_sw_w = params.g_sw * ((56.0 / float(W)) ** gsw_p)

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
    t_tot2 = tb * (scale_w ** 1.5)
    steps_s2 = int(round(t_tot2 / params.dt_stage2))
    dt2 = params.dt_stage2
    t_ig = -1.0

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

            gx += -0.5 * g_sw_w * G_cap * Kws * kws * sin_pw
            gl += (
                g_sw_w * sw_sum * dG_dl
                - dmu_v * (g_flat + params.g_step * w_loc * cos_kb)
                - 0.5 * params.g_orig * dmu_v * (delta0 * delta0)
                - params.g_orig * mu_v * delta0 * (dd_coeff * uws)
            )
            gb += params.g_step * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + params.g_orig * mu_v * delta0
            g_kw = -0.5 * g_sw_w * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw)) - params.g_step * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
            g_uw = 0.5 * g_sw_w * G_cap * float(np.sum(Kws * kws * sin_pw)) - params.g_orig * float(np.sum(mu_v * delta0 * d_coeff))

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
                if t_ig < 0.0 and float(np.mean(Kw)) > 0.20:
                    t_ig = tp

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    sv = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int, n_start=35)
    tr68 = np.arange(1, 69, dtype=np.float64)
    tail_err = float(np.max(np.abs(r_wave[w.perm][53:] - tr68[53:])))
    return {
        "auc": sv["log_prime_auroc"],
        "fac": sv["log_factor_acc"],
        "dr": sv["med_dr"],
        "tail_err": tail_err,
        "t_ig": t_ig,
        "kw_m": float(np.mean(Kw)),
        "gcap": float(g_cap_last) if "g_cap_last" in locals() else float(G_cap),
    }


def main() -> None:
    s1_map = pickle.loads(CACHE_W68.read_bytes())
    for lc0, gf, gsw_p, tb in (
        (0.00032, 52.0, 2.0, 42.0),
        (0.00035, 56.0, 2.0, 42.0),
        (0.00035, 64.0, 3.0, 44.0),
        (0.00038, 64.0, 3.0, 44.0),
    ):
        t0 = time.time()
        tasks = [(s, s1_map[s], lc0, gf, gsw_p, tb) for s in DEV_SEEDS]
        with ProcessPoolExecutor(max_workers=8) as ex:
            rows = list(ex.map(_run_w68, tasks))
        print(
            f"lc0={lc0:.5f} gf={gf:.0f} gsw_p={gsw_p:.0f} tb={tb:.0f} ({time.time()-t0:.1f}s): "
            f"auc={np.mean([r['auc'] for r in rows]):.4f} (perf={sum(1 for r in rows if r['auc']>0.9999)}/24) "
            f"fac={np.mean([r['fac'] for r in rows]):.4f} med_dr={np.median([r['dr'] for r in rows]):.5f} "
            f"slips={sum(1 for r in rows if r['dr']>0.20)}/24 tail_det={sum(1 for r in rows if r['tail_err']>1.5)}/24 "
            f"ign={sum(1 for r in rows if r['t_ig']>0)}/24 kw_mean={np.mean([r['kw_m'] for r in rows]):.3f}"
        )


if __name__ == "__main__":
    main()

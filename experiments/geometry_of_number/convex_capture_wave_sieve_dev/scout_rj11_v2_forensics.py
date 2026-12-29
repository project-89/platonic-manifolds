"""DEV Scout v2 — Microscopic Forensics & Metallurgical Re-Anneal Test on DEV Worlds (< 1250000).

1. Runs R-J10 Stage 1 across 32 DEV W=56 worlds (1200001..1200032) and 24 DEV W=84 worlds (1220001..1220024)
   to find every single Stage-1 stranded vertex and folded upper ribbon and inspect its exact state
   (x, K_true, K_lie, operator lock, F_conf vs unfolded ground truth).
2. Tests pure-physics Stage-1B Thermal Re-Annealing (cyclical warm-to-cold sigma(t) pulse after initial
   lie-cauterization, keeping autonomous post-anneal dw/dt = dsigma/dt = 0) and broader repulsion range
   during cooling to see if ALL stranded primes AND folded upper ribbons self-heal to 0% prime detachments!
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
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.prefreeze_scale_wave_sieve.physics import (
    PrefreezeScaleWaveCrystalParams,
    bessel_r0,
    compute_channel_weights,
    cosine_cool,
    eta_u_for_span,
    eval_conformal_free_capital,
    eval_log_dirichlet_chi2_sieve,
    init_conformal_batch,
    r_batch_for_span,
    run_conformal_stage1,
    settle_prefreeze_rouse_wave_crystal,
)
from experiments.geometry_of_number.prefreeze_scale_wave_sieve.worlds import (
    is_prime,
    make_manybody_anonymous_world,
)


def run_stage1_cycle1_batch(
    W: int,
    M_op: int,
    edges: np.ndarray,
    seed: int,
    params: PrefreezeScaleWaveCrystalParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Cycle 1 once and return the full r_batch ensemble for fast causal Cycle-2 branching."""
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale_base = (np.mean(N_op) / N_op) ** params.deg_power
    w_target_op, w_target_edge = compute_channel_weights(edges, M_op, params.cap_power)

    scale_w = float(W) / 56.0 if W > 56 else 1.0
    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    beta_cold = params.beta_base / (sr * sr)
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    r_batch = r_batch_for_span(W, params)

    sig_h = params.sigma_hot / scale_w
    eta_u = eta_u_for_span(W, params.eta_u_base, use_rouse_scaling=True)
    elb_w_scale = 1.0 / (scale_w * scale_w)
    t_cool1 = params.t_cool1 * (scale_w * scale_w)
    t_k_start1 = params.k_start1_frac * t_cool1
    t_k_span1 = params.t_k_span1 * (scale_w * scale_w)
    t_w_start1 = params.w_start1_frac * t_cool1
    t_w_span1 = max(1e-6, (params.w_end1_frac - params.w_start1_frac) * t_cool1)

    dt1 = params.dt_stage1
    steps_c1 = int(round(params.steps_stage1 * (scale_w * scale_w)))

    rng = np.random.default_rng(seed)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0, dtype=np.float64)

    gd1 = tau_c_w * beta_cold
    for st in range(steps_c1):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, t_cool1)
            sig = sig_c + (sig_h - sig_c) * wc
            elb_base = elb_w_scale * min(params.eta_lb_coarse, params.eta_lb_stage1_cold * ((sig / sig_c) ** 2))
            ek = 0.0 if tp < t_k_start1 else params.eta_k * min(1.0, (tp - t_k_start1) / t_k_span1)
            rw_s = 0.0 if tp <= t_w_start1 else (1.0 - cosine_cool(tp - t_w_start1, t_w_span1)[0])
            w_op_now = 1.0 + rw_s * (w_target_op - 1.0)
            w_edge_now = (1.0 + rw_s * (w_target_edge - 1.0))[None, :]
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
            lg = -beta_cold * (dfx * dfx + dfy * dfy)
            lg -= np.max(lg, axis=2, keepdims=True)
            P = np.exp(lg)
            P /= np.sum(P, axis=2, keepdims=True)
            Ps = P + np.swapaxes(P, 1, 2)
            gx += 2.0 * gd1 * np.sum(Ps * dfx, axis=2)
            gy += 2.0 * gd1 * np.sum(Ps * dfy, axis=2)
            gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            if ek <= 0.0:
                dk = np.zeros_like(Ks)
            else:
                dk = ek * (bessel_r0(Ks + params.k_obs) * ce - 2.0 * Ks / params.r_e)
            if stage == 0:
                xm, ym = x + 0.5 * dt1 * eta_u * gx, y + 0.5 * dt1 * eta_u * gy
                lm, bm = ls + 0.5 * dt1 * elb_vec * gl, bs + 0.5 * dt1 * elb_vec * gb
                Km = np.maximum(K + 0.5 * dt1 * dk, 1e-30)
            else:
                x, y = x + dt1 * eta_u * gx, y + dt1 * eta_u * gy
                lam, bt = lam + dt1 * elb_vec * gl, bt + dt1 * elb_vec * gb
                K = np.maximum(K + dt1 * dk, 1e-30)
    return x, y, lam, bt, K


def run_stage1_cycle2_from_batch(
    W: int,
    M_op: int,
    edges: np.ndarray,
    c1_batch: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    params: PrefreezeScaleWaveCrystalParams,
    mode: str = "reanneal_v1",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Branch Cycle 2 warm defect-healing re-anneal from saved Cycle 1 batch."""
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale_base = (np.mean(N_op) / N_op) ** params.deg_power
    w_target_op, w_target_edge = compute_channel_weights(edges, M_op, params.cap_power)

    scale_w = float(W) / 56.0 if W > 56 else 1.0
    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    beta_cold = params.beta_base / (sr * sr)
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    eta_u = eta_u_for_span(W, params.eta_u_base, use_rouse_scaling=True)
    elb_w_scale = 1.0 / (scale_w * scale_w)
    dt1 = params.dt_stage1

    x, y, lam, bt, K = (a.copy() for a in c1_batch)
    F1, _, _, _ = eval_conformal_free_capital(
        x, y, lam, bt, K, edges, params.r_e, sig_c, params.g1, params.gv, params.gy,
        tau_c_w, beta_cold, k_obs=params.k_obs, w_edge=w_target_edge,
    )
    if mode == "rj10_only":
        best = int(np.argmax(F1))
        return x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()

    n_keep = min(6, len(x))
    top_idx = np.argsort(F1)[::-1][:n_keep]
    x, y, lam, bt, K = x[top_idx].copy(), y[top_idx].copy(), lam[top_idx].copy(), bt[top_idx].copy(), K[top_idx].copy()

    sig_heal = 1.85 if mode == "reanneal_v1" else 2.20
    t_bell = (18.0 if mode == "reanneal_v1" else 22.0) * (scale_w * scale_w)
    t_settle = 10.0 * (scale_w * scale_w)
    steps_c2 = int(round((t_bell + t_settle) / dt1))
    elb_cold_vec = ((elb_w_scale * params.eta_lb_stage1_cold * deg_scale_base) / w_target_op)[None, :]

    for st in range(steps_c2):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            if tp < t_bell:
                s_bell = math.sin(math.pi * tp / t_bell)
                wh = s_bell * s_bell
            else:
                wh = 0.0
            sig = sig_c + (sig_heal - sig_c) * wh
            beta_now = beta_cold / (1.0 + 16.0 * wh)
            gd_now = (tau_c_w * (1.0 + 1.5 * wh)) * beta_now
            eu_now = eta_u * min(6.0, sig / sig_c)
            elb_now = elb_cold_vec / (1.0 + 25.0 * wh)
            k_obs_now = params.k_obs + (0.06 * wh if mode == "reanneal_v2_nucleate" else 0.0)

            xs, ys, ls, bs, Ks = (x, y, lam, bt, K) if stage == 0 else (xm, ym, lm, bm, Km)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
            dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op]
            dy = em * ys[:, dst] - ep * ys[:, src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            wk = w_target_edge[None, :] * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
            gx = (
                (kfx * em) @ M_dst
                - (kfx * ep) @ M_src
                - params.g1 * np.sum(xs, axis=1, keepdims=True)
                - (params.gv / float(W)) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
            )
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, :, None] - xs[:, None, :], ys[:, :, None] - ys[:, None, :]
            lg = -beta_now * (dfx * dfx + dfy * dfy)
            lg -= np.max(lg, axis=2, keepdims=True)
            P = np.exp(lg)
            P /= np.sum(P, axis=2, keepdims=True)
            Ps = P + np.swapaxes(P, 1, 2)
            gx += 2.0 * gd_now * np.sum(Ps * dfx, axis=2)
            gy += 2.0 * gd_now * np.sum(Ps * dfy, axis=2)
            gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            dk = params.eta_k * (bessel_r0(Ks + k_obs_now) * ce - 2.0 * Ks / params.r_e)
            if stage == 0:
                xm, ym = x + 0.5 * dt1 * eu_now * gx, y + 0.5 * dt1 * eu_now * gy
                lm, bm = ls + 0.5 * dt1 * elb_now * gl, bs + 0.5 * dt1 * elb_now * gb
                Km = np.maximum(K + 0.5 * dt1 * dk, 1e-30)
            else:
                x, y = x + dt1 * eu_now * gx, y + dt1 * eu_now * gy
                lam, bt = lam + dt1 * elb_now * gl, bt + dt1 * elb_now * gb
                K = np.maximum(K + dt1 * dk, 1e-30)

    F2, _, _, _ = eval_conformal_free_capital(
        x, y, lam, bt, K, edges, params.r_e, sig_c, params.g1, params.gv, params.gy,
        tau_c_w, beta_cold, k_obs=params.k_obs, w_edge=w_target_edge,
    )
    best = int(np.argmax(F2))
    return x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()


def _test_seed_all_modes(args: Tuple[int, int]) -> Dict[str, Dict[str, Any]]:
    seed, W = args
    w = make_manybody_anonymous_world(seed, W=W, frac_lie=0.25, holdout_frac=0.06)
    params = PrefreezeScaleWaveCrystalParams()
    ode_seed = (seed * 1009 + W * 37) % (2 ** 31 - 1)
    c1_batch = run_stage1_cycle1_batch(w.W, w.M_op, w.obs_edges, ode_seed, params)
    n_start = 25 if W == 56 else (35 if W == 68 else 43)
    tr = np.arange(1, W + 1, dtype=np.float64)
    prime_mask = np.array([is_prime(n) and n >= n_start for n in range(1, W + 1)], dtype=bool)

    out_by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in ("rj10_only", "reanneal_v1", "reanneal_v2_nucleate"):
        s1 = run_stage1_cycle2_from_batch(w.W, w.M_op, w.obs_edges, c1_batch, params, mode=mode)
        res = settle_prefreeze_rouse_wave_crystal(
            w.W, w.M_op, w.obs_edges, "prefreeze_rouse_warp_clr", ode_seed, params, s1_state=s1
        )
        rw = res["r_wave"]
        dr = np.abs(rw[w.perm] - tr)
        sv = eval_log_dirichlet_chi2_sieve(rw, w.perm, w.true_int, n_start=n_start)
        bad_ints = [int(n) for n in range(1, W + 1) if dr[n - 1] > 0.5]
        out_by_mode[mode] = {
            "seed": seed,
            "auc": float(sv["log_prime_auroc"]),
            "fac": float(sv["log_factor_acc"]),
            "med_dr": float(sv["med_dr"]),
            "max_dr": float(sv["max_dr"]),
            "tail_det": 1.0 if float(sv["tail_max_dr"]) > 1.50 else 0.0,
            "prime_det": 1.0 if float(np.max(dr[prime_mask])) > 0.50 else 0.0,
            "any_det": 1.0 if float(np.max(dr)) > 1.50 else 0.0,
            "mult2": 1.0 if float(res["n_mult"]) >= 1.99 else 0.0,
            "ign": 1.0 if float(res["t_ignite"]) >= 0.0 else 0.0,
            "slip": 1.0 if float(sv["med_dr"]) > 0.20 else 0.0,
            "bad_ints": bad_ints,
        }
    return out_by_mode


def main() -> None:
    t0 = time.time()
    # Strictly DEV seeds < 1250000 (36 W=56 worlds, 24 W=68 worlds, 24 W=84 worlds)
    s56 = tuple(range(1200001, 1200037))
    s68 = tuple(range(1210001, 1210025))
    s84 = tuple(range(1220001, 1220025))

    for W, seeds in ((56, s56), (68, s68), (84, s84)):
        print(f"\n=== SCALE W = {W} (n = {len(seeds)} DEV WORLDS) ===", flush=True)
        tasks = [(s, W) for s in seeds]
        with ProcessPoolExecutor(max_workers=8) as ex:
            all_res = list(ex.map(_test_seed_all_modes, tasks))
        for mode in ("rj10_only", "reanneal_v1", "reanneal_v2_nucleate"):
            rows = [d[mode] for d in all_res]
            auc = float(np.mean([r["auc"] for r in rows]))
            fac = float(np.mean([r["fac"] for r in rows]))
            pdet = float(np.mean([r["prime_det"] for r in rows]))
            adet = float(np.mean([r["any_det"] for r in rows]))
            tdet = float(np.mean([r["tail_det"] for r in rows]))
            m2 = float(np.mean([r["mult2"] for r in rows]))
            ig = float(np.mean([r["ign"] for r in rows]))
            sl = float(np.mean([r["slip"] for r in rows]))
            defects = [(r["seed"], r["bad_ints"]) for r in rows if len(r["bad_ints"]) > 0]
            print(
                f"  [{mode:20s}] auc={auc:.4f} fac={fac:.4f} mult2={m2:.3f} ign={ig:.3f} slip={sl:.3f} "
                f"p_det={pdet:.3f} tail_det={tdet:.3f} any_det={adet:.3f} (defects={len(defects)}/{len(rows)})",
                flush=True,
            )
            if defects:
                print(f"    sample defects: {defects[:6]}", flush=True)
    print(f"\nElapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

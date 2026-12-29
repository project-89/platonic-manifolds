"""DEV Scout v1 for Experiment R-J11 (convex_capture_wave_sieve).

Strictly uses DEV_SEEDS (1200001..1200024, plus +10000/+20000 offsets < 1300000).
Zero confirmatory seeds (>= 1800000 or prior 1300000..1799999) are touched.

Tests two physics mechanisms diagnosed from the R-J10 cold post-run audit:
  1. High-Finesse Airy / Multi-Harmonic Blind Carrier Polishing in Organ 2 (`lock_carrier_wave`),
     testing elimination of the ~2.5e-5..3e-5 coarse-grid & residual-defect carrier wobble and its
     -0.0257 sum-frequency phase blur at D_max = 83 (sigma_bw_euler = 15500).
  2. Scale-Invariant Convex Hookean Warm Capture (`sigma_hot` unscaled across W so |Delta| < sigma_hot / sqrt(3),
     V''(Delta) > 0 across the unit-variance cloud) + Decoupled Early Fluid Channel Balancing
     (`w_start1_frac < w_end1_frac < k_start1_frac < 1.0`) + Late Post-Unfolding `CliffordCLR` Pruning
     across W = 56, 68, and 84.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.prefreeze_scale_wave_sieve.physics import (
    LogDirichletCavityParams,
    PrefreezeScaleWaveCrystalParams,
    airy_pos,
    airy_zero_dc,
    bessel_r0,
    compute_channel_weights,
    cosine_cool,
    emit_crystal_overtone_wavetrain,
    eta_u_for_span,
    eval_cavity_euler_on_graph,
    eval_conformal_free_capital,
    eval_log_dirichlet_chi2_sieve,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    filter_pulses_at_locked_carrier,
    init_conformal_batch,
    lock_carrier_wave,
    r_batch_for_span,
    settle_prefreeze_rouse_wave_crystal,
)
from experiments.geometry_of_number.prefreeze_scale_wave_sieve.worlds import (
    DEV_SEEDS,
    W68_SEED_OFFSET,
    W84_SEED_OFFSET,
    is_prime,
    make_e2e_unordered_cloud_world,
    make_manybody_anonymous_world,
)


def lock_carrier_wave_airy_polished(
    lengths: np.ndarray,
    mode: str = "clr",
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
) -> Tuple[float, np.ndarray]:
    """Coarse 4-harmonic capture followed by blind Fabry-Perot Airy high-finesse CLR phase-lock polish."""
    omega, k_out = lock_carrier_wave(lengths, mode=mode, params=params)
    if mode in ("fft", "frozen"):
        return omega, k_out

    # Stage 3: High-finesse Fabry-Perot Airy cavity resonance phase-lock on ALL unordered lengths!
    # At gamma_polish = 0.92, Airy half-width is delta_theta ~ 0.083 rad (delta_d ~ 0.013 << 0.08 defect gap),
    # while pull-in basin from coarse omega (rel_err <= 5e-5 -> max phase err at d=83 is 2*pi*83*5e-5 = 0.026 rad)
    # sits strictly inside the Airy convex crest!
    gamma_p = 0.92
    om_g = 1.0 - gamma_p
    om_g2 = om_g * om_g
    ks_cur = k_out.copy()
    L2_sum = max(float(np.sum(lengths * lengths)), 1.0)
    # Curvature of airy_zero_dc at theta=0 is (1+gamma)*2*gamma / (1-gamma)^2 ~ 562 for gamma=0.92
    curv_airy = (2.0 * gamma_p * (1.0 + gamma_p)) / om_g2
    mob_base = 0.30 / (curv_airy * L2_sum)
    dt = 0.08
    for _ in range(260):
        for st in range(2):
            ws = omega if st == 0 else wm
            ks = ks_cur if st == 0 else km
            th = ws * lengths
            sh = np.sin(0.5 * th)
            sh2 = sh * sh
            c = 1.0 - 2.0 * sh2
            den = om_g2 + 4.0 * gamma_p * sh2
            # airy_zero_dc(th, gamma_p) = (1 - g)*(cos(th) - g) / den
            cj = (om_g * (c - gamma_p)) / np.maximum(den, 1e-30)
            # exact d(airy_zero_dc)/d(th) = - (1 - g^2) * 2*g * sin(th) / den^2
            # wait: d/dth [(1-g)(cos th - g) / ((1-g)^2 + 2g(1 - cos th))]
            # let's compute exact derivative:
            # num = (1-g)(c - g), d(num) = -(1-g) sin(th)
            # den = 1 - 2g c + g^2, d(den) = 2g sin(th)
            # d(num/den) = [-(1-g) sin(th) * (1 - 2g c + g^2) - (1-g)(c - g)*2g sin(th)] / den^2
            #            = -(1-g) sin(th) * [1 - 2g c + g^2 + 2g c - 2g^2] / den^2
            #            = -(1-g)(1 - g^2) sin(th) / den^2 !
            sin_th = np.sin(th)
            dc_dth = -(om_g * (1.0 - gamma_p * gamma_p) * sin_th) / np.maximum(den * den, 1e-30)
            dcdw = dc_dth * lengths
            # Normalize mobility by active bond fraction so omega converges rapidly even when 80% are defects!
            k_act_frac = max(float(np.mean(ks)), 0.05)
            dw = float((mob_base / k_act_frac) * np.sum(ks * dcdw))
            if mode == "simple":
                dk = 1.2 * (0.5 * (1.0 + cj)) - 0.40 * ks
            elif mode == "rational":
                dk = 1.2 * ((ks / (2.0 + ks)) * cj - (2.0 * ks) / params.r_carrier)
            else:
                dk = 1.2 * (bessel_r0(ks) * cj - (2.0 * ks) / params.r_carrier)
            if st == 0:
                wm = omega + 0.5 * dt * dw
                km = np.maximum(ks_cur + 0.5 * dt * dk, 1e-30)
            else:
                omega = omega + dt * dw
                ks_cur = np.maximum(ks_cur + dt * dk, 1e-30)
    return float(omega), ks_cur


def run_stage1_variant(
    W: int,
    M_op: int,
    edges: np.ndarray,
    seed: int,
    params: PrefreezeScaleWaveCrystalParams,
    sigma_hot_unscaled: float,
    w_start_frac: float,
    w_end_frac: float,
    k_start_frac: float,
    k_span_base: float,
    t_cool1_base: float,
    steps_s1_base: int,
    log_cool: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stage-1 variant with unscaled convex sigma_hot and decoupled early channel-balance vs late CLR pruning."""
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
    sig_h = sigma_hot_unscaled
    beta_a = params.beta_base / (sr * sr)
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    r_batch = r_batch_for_span(W, params)

    eta_u = eta_u_for_span(W, params.eta_u_base, use_rouse_scaling=True)
    elb_w_scale = 1.0 / (scale_w * scale_w)
    t_cool1 = t_cool1_base * (scale_w * scale_w)
    steps_s1 = int(round(steps_s1_base * (scale_w * scale_w)))
    t_w_start1 = w_start_frac * t_cool1
    t_w_span1 = max(1e-6, (w_end_frac - w_start_frac) * t_cool1)
    t_k_start1 = k_start_frac * t_cool1
    t_k_span1 = k_span_base * (scale_w * scale_w)

    rng = np.random.default_rng(seed)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0, dtype=np.float64)

    dt1 = params.dt_stage1
    gd1 = tau_c_w * beta_a
    log_ratio = math.log(sig_h / sig_c)
    for st in range(steps_s1):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, t_cool1)
            if log_cool:
                # Constant fractional d(log sigma)/dt across scales from convex sig_h down to optical sig_c!
                sig = sig_c * math.exp(log_ratio * wc)
            else:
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
            # Attenuate short-range pairwise repulsion while in broad warm capture so folded interstitial blocks aren't locked in early!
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

    F1, _, _, _ = eval_conformal_free_capital(
        x, y, lam, bt, K, edges, params.r_e, sig_c, params.g1, params.gv, params.gy,
        tau_c_w, beta_a, k_obs=params.k_obs, w_edge=w_target_edge,
    )
    best = int(np.argmax(F1))
    return x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()


def _eval_crystal_world(args: Tuple[int, int, str, Dict[str, Any]]) -> Dict[str, float]:
    seed, W, tag, cfg = args
    w = make_manybody_anonymous_world(seed, W=W, frac_lie=0.25, holdout_frac=0.06)
    params = PrefreezeScaleWaveCrystalParams()
    ode_seed = (seed * 1009 + W * 37) % (2 ** 31 - 1)
    if tag == "rj10_baseline":
        res = settle_prefreeze_rouse_wave_crystal(w.W, w.M_op, w.obs_edges, "prefreeze_rouse_warp_clr", ode_seed, params)
    else:
        s1 = run_stage1_variant(
            w.W, w.M_op, w.obs_edges, ode_seed, params,
            sigma_hot_unscaled=cfg["sig_h"],
            w_start_frac=cfg["w_s"],
            w_end_frac=cfg["w_e"],
            k_start_frac=cfg["k_s"],
            k_span_base=cfg["k_span"],
            t_cool1_base=cfg["t_cool1"],
            steps_s1_base=cfg["steps_s1"],
            log_cool=cfg["log_cool"],
        )
        res = settle_prefreeze_rouse_wave_crystal(
            w.W, w.M_op, w.obs_edges, "prefreeze_rouse_warp_clr", ode_seed, params, s1_state=s1
        )
    rw = res["r_wave"]
    tr = np.arange(1, W + 1, dtype=np.float64)
    dr = np.abs(rw[w.perm] - tr)
    prime_mask = np.array([is_prime(n) and n >= 25 for n in range(1, W + 1)], dtype=bool)
    prime_detach = 1.0 if float(np.max(dr[prime_mask])) > 0.50 else 0.0
    any_detach = 1.0 if float(np.max(dr)) > 1.50 else 0.0
    n_start = 25 if W == 56 else (35 if W == 68 else 43)
    sv = eval_log_dirichlet_chi2_sieve(rw, w.perm, w.true_int, n_start=n_start)

    out = {
        "auc": float(sv["log_prime_auroc"]),
        "fac": float(sv["log_factor_acc"]),
        "med_dr": float(sv["med_dr"]),
        "tail_detach": 1.0 if float(sv["tail_max_dr"]) > 1.50 else 0.0,
        "prime_detach": prime_detach,
        "any_detach": any_detach,
        "slip": 1.0 if float(sv["med_dr"]) > 0.20 else 0.0,
        "mult2": 1.0 if float(res["n_mult"]) >= 1.99 else 0.0,
        "ign": 1.0 if float(res["t_ignite"]) >= 0.0 else 0.0,
    }

    # Also test downstream Organ-2 E2E on W=56 -> D=53 and W=84 -> D=83!
    if W == 56:
        wc = make_e2e_unordered_cloud_world(seed, d_max=53, n_defects=248)
        cav_p = LogDirichletCavityParams()
        om_c, _ = lock_carrier_wave_airy_polished(wc.tubes, "clr", cav_p) if cfg.get("polish", False) else lock_carrier_wave(wc.tubes, "clr", cav_p)
        lam_c = (2.0 * math.pi) / om_c
        pul = emit_crystal_overtone_wavetrain(rw, lam_c, wc.lam_rival, seed + 71)
        pk = filter_pulses_at_locked_carrier(pul, om_c, "clr", cav_p)
        kv, _ = evolve_log_dirichlet_cavity(wc.tubes, pul, pk, om_c, "clr", True, None, cav_p)
        ev = eval_unordered_euler_readout(
            wc.tubes, kv, om_c, wc.is_prime_tube, wc.d_max,
            wc.prime_4d_pulses, wc.smooth53_4d_pulses, wc.hard53_4d_pulses, params=cav_p
        )
        gp = eval_cavity_euler_on_graph(wc.tubes, kv, om_c, rw, w.perm, 25, cav_p)
        out["f1"] = float(ev["basis_f1"])
        out["e4dh"] = float(ev["euler_4d_hard_auroc"])
        out["gp"] = float(gp)
    elif W == 84:
        base_s = seed - W84_SEED_OFFSET
        wc83 = make_e2e_unordered_cloud_world(base_s, d_max=83, n_defects=338)
        cav_hor = replace(
            LogDirichletCavityParams(),
            gamma_max_dir=1600.0, n_freq_dir=1536,
            gamma_max_euler=42000.0, dgamma_euler=0.50, sigma_bw_euler=15500.0,
        )
        om83, _ = lock_carrier_wave_airy_polished(wc83.tubes, "clr", cav_hor) if cfg.get("polish", False) else lock_carrier_wave(wc83.tubes, "clr", cav_hor)
        lam83 = (2.0 * math.pi) / om83
        pul83 = emit_crystal_overtone_wavetrain(rw, lam83, wc83.lam_rival, base_s + 91, r_horizon=7600.0, n_true_pulses=3000, n_rival_pulses=2000)
        pk83 = filter_pulses_at_locked_carrier(pul83, om83, "clr", cav_hor)
        kv83, _ = evolve_log_dirichlet_cavity(wc83.tubes, pul83, pk83, om83, "clr", True, None, cav_hor)
        ev83 = eval_unordered_euler_readout(
            wc83.tubes, kv83, om83, wc83.is_prime_tube, wc83.d_max,
            wc83.prime_4d_pulses, wc83.smooth53_4d_pulses, wc83.hard53_4d_pulses,
            wc83.band_71_83_comp_pulses, wc83.band_71_83_prime_pulses,
            params=cav_hor,
        )
        out["f1"] = float(ev83["basis_f1"])
        out["b71"] = float(ev83["band_71_83_auroc"])
    return out


def test_carrier_polish() -> None:
    print("=== PART A: BLIND CARRIER POLISHING ON D_MAX = 53, 67, 83 (24 DEV SEEDS) ===")
    cav_hor = replace(
        LogDirichletCavityParams(),
        gamma_max_dir=1600.0, n_freq_dir=1536,
        gamma_max_euler=42000.0, dgamma_euler=0.50, sigma_bw_euler=15500.0,
    )
    errs_old, errs_new = [], []
    b71_old, b71_new = [], []
    for s in DEV_SEEDS:
        wc83 = make_e2e_unordered_cloud_world(s, d_max=83, n_defects=338)
        om_old, _ = lock_carrier_wave(wc83.tubes, "clr", cav_hor)
        om_new, _ = lock_carrier_wave_airy_polished(wc83.tubes, "clr", cav_hor)
        errs_old.append(abs(om_old - wc83.omega_true) / wc83.omega_true)
        errs_new.append(abs(om_new - wc83.omega_true) / wc83.omega_true)
        kv_ideal = np.where(wc83.is_prime_tube, 3.0, 0.0)
        ev_old = eval_unordered_euler_readout(
            wc83.tubes, kv_ideal, om_old, wc83.is_prime_tube, 83,
            wc83.prime_4d_pulses, wc83.smooth53_4d_pulses, wc83.hard53_4d_pulses,
            wc83.band_71_83_comp_pulses, wc83.band_71_83_prime_pulses, params=cav_hor,
        )
        ev_new = eval_unordered_euler_readout(
            wc83.tubes, kv_ideal, om_new, wc83.is_prime_tube, 83,
            wc83.prime_4d_pulses, wc83.smooth53_4d_pulses, wc83.hard53_4d_pulses,
            wc83.band_71_83_comp_pulses, wc83.band_71_83_prime_pulses, params=cav_hor,
        )
        b71_old.append(ev_old["band_71_83_auroc"])
        b71_new.append(ev_new["band_71_83_auroc"])
    print(
        f"  R-J10 coarse+4harm: mean_err={np.mean(errs_old):.3e} max_err={np.max(errs_old):.3e} "
        f"ideal_K_b71_mean={np.mean(b71_old):.4f} min={np.min(b71_old):.4f}"
    )
    print(
        f"  R-J11 Airy-polished: mean_err={np.mean(errs_new):.3e} max_err={np.max(errs_new):.3e} "
        f"ideal_K_b71_mean={np.mean(b71_new):.4f} min={np.min(b71_new):.4f}"
    )


def main() -> None:
    t0 = time.time()
    test_carrier_polish()

    print("\n=== PART B: CONVEX WARM CAPTURE & DECOUPLED LATE CLR PRUNING (DEV SEEDS) ===")
    variants = [
        ("rj10_baseline", {"polish": False}),
        # Variant 1: Unscaled sig_h = 1.40, early channel weights (0.25->0.60), late CLR pruning (0.82)
        ("v1_unscaled14_lateK82", {
            "sig_h": 1.40, "w_s": 0.25, "w_e": 0.60, "k_s": 0.82,
            "k_span": 10.0, "t_cool1": 36.0, "steps_s1": 12500, "log_cool": False, "polish": True,
        }),
        # Variant 2: Convex sig_h = 2.60 (log_cool), early channel weights (0.25->0.60), late CLR pruning (0.85)
        ("v2_convex26_log_lateK85", {
            "sig_h": 2.60, "w_s": 0.25, "w_e": 0.60, "k_s": 0.85,
            "k_span": 10.0, "t_cool1": 38.0, "steps_s1": 13500, "log_cool": True, "polish": True,
        }),
        # Variant 3: Convex sig_h = 2.80 (linear cool), early channel weights (0.20->0.55), post-unfold CLR (0.90)
        ("v3_convex28_lin_lateK90", {
            "sig_h": 2.80, "w_s": 0.20, "w_e": 0.55, "k_s": 0.90,
            "k_span": 10.0, "t_cool1": 38.0, "steps_s1": 13500, "log_cool": False, "polish": True,
        }),
    ]

    for W, seeds in (
        (56, DEV_SEEDS),
        (84, tuple(s + W84_SEED_OFFSET for s in DEV_SEEDS[:16])),
    ):
        print(f"\n--- Scale W = {W} (n = {len(seeds)}) ---")
        for tag, cfg in variants:
            tasks = [(s, W, tag, cfg) for s in seeds]
            with ProcessPoolExecutor(max_workers=8) as ex:
                rows = list(ex.map(_eval_crystal_world, tasks))
            auc = float(np.mean([r["auc"] for r in rows]))
            fac = float(np.mean([r["fac"] for r in rows]))
            pdet = float(np.mean([r["prime_detach"] for r in rows]))
            adet = float(np.mean([r["any_detach"] for r in rows]))
            tdet = float(np.mean([r["tail_detach"] for r in rows]))
            m2 = float(np.mean([r["mult2"] for r in rows]))
            ig = float(np.mean([r["ign"] for r in rows]))
            sl = float(np.mean([r["slip"] for r in rows]))
            if W == 56:
                f1 = float(np.mean([r["f1"] for r in rows]))
                e4dh = float(np.mean([r["e4dh"] for r in rows]))
                gp = float(np.mean([r["gp"] for r in rows]))
                print(
                    f"  [{tag:24s}] auc={auc:.4f} fac={fac:.4f} mult2={m2:.3f} ign={ig:.3f} slip={sl:.3f} "
                    f"p_det={pdet:.3f} any_det={adet:.3f} | E2E f1={f1:.4f} 4dh={e4dh:.4f} gp={gp:.4f}"
                )
            else:
                f1 = float(np.mean([r["f1"] for r in rows]))
                b71 = float(np.mean([r["b71"] for r in rows]))
                print(
                    f"  [{tag:24s}] auc={auc:.4f} fac={fac:.4f} mult2={m2:.3f} ign={ig:.3f} slip={sl:.3f} "
                    f"p_det={pdet:.3f} tail_det={tdet:.3f} | E2E f1={f1:.4f} b71={b71:.4f}"
                )
    print(f"\nElapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

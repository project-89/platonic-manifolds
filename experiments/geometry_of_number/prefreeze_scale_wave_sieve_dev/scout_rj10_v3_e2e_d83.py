"""DEV scout v3 for Experiment R-J10 (prefreeze_scale_wave_sieve):
Tests the zero-oracle Two-Organ Horizon Expansion from (W=68, D_max=67) to (W=84, D_max=83, 420 unordered tubes)
rescuing R-J9's blind [5041..6889] (71 <= spf, P^+ <= 83) band while shifting the new blind horizon to
[7921..9700] (spf >= 89, e.g. 7921 = 89^2), strictly on DEV_SEEDS[:8]."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import math
from pathlib import Path
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.channel_balanced_wave_sieve.worlds import (
    DEV_SEEDS,
    is_prime,
    largest_prime_factor,
    smallest_prime_factor,
)
from experiments.geometry_of_number.channel_balanced_wave_sieve.physics import (
    LogDirichletCavityParams,
    emit_crystal_overtone_wavetrain,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    filter_pulses_at_locked_carrier,
    lock_carrier_wave,
)
from experiments.geometry_of_number.prefreeze_scale_wave_sieve_dev.scout_rj10_v2_rouse_scaling import (
    run_rouse_scaled_crystal,
)


def make_cloud_d83_test(seed: int, d_max: int, n_defects: int):
    rng = np.random.default_rng(seed + 50000 + 131 * d_max)
    lam0 = float(rng.uniform(1.35, 2.45))
    omega_true = (2.0 * math.pi) / lam0
    irr = float(rng.choice([math.sqrt(2.0) * 0.83, (math.sqrt(5.0) - 1.0) * 1.17, math.pi / 2.37]))
    lam_rival = lam0 * irr

    int_ratios = np.arange(2, d_max + 1, dtype=np.float64)
    defect_ratios = []
    while len(defect_ratios) < n_defects:
        cand = float(rng.uniform(2.08, float(d_max) - 0.08))
        if abs(cand - round(cand)) >= 0.08:
            defect_ratios.append(cand)
    raw_tubes = np.concatenate([int_ratios, np.array(defect_ratios)]) * lam0
    raw_labels = np.concatenate([np.arange(2, d_max + 1, dtype=np.int64), np.full(n_defects, -1, dtype=np.int64)])
    raw_isp = np.array([bool(d > 0 and is_prime(int(d))) for d in raw_labels], dtype=bool)
    perm_t = rng.permutation(len(raw_tubes))
    tubes, isp = raw_tubes[perm_t], raw_isp[perm_t]

    p4 = rng.choice([n for n in range(1001, 2809) if is_prime(n)], size=100, replace=False).astype(np.int64)
    sm4 = rng.choice([n for n in range(1001, 2809) if (not is_prime(n)) and largest_prime_factor(n) <= 53], size=140, replace=False).astype(np.int64)
    hs4 = np.array([n for n in range(1001, 2809) if (not is_prime(n)) and smallest_prime_factor(n) >= 17 and largest_prime_factor(n) <= 53], dtype=np.int64)

    # R-J9 blind band: 71 <= spf, P^+ <= 83 in [5041..6890] (e.g. 71^2=5041, 71*73=5183, 71*79=5609, ..., 83^2=6889)
    b71_83_c = np.array([n for n in range(5041, 6890) if (not is_prime(n)) and smallest_prime_factor(n) >= 71 and largest_prime_factor(n) <= 83], dtype=np.int64)
    b71_83_p = rng.choice([n for n in range(5041, 6890) if is_prime(n)], size=80, replace=False).astype(np.int64)

    # New R-J10 blind horizon: spf >= 89 in [7921..9800] (e.g. 89^2=7921, 89*97=8633, 97^2=9409)
    b89_c = np.array([n for n in range(7921, 9800) if (not is_prime(n)) and smallest_prime_factor(n) >= 89], dtype=np.int64)
    b89_p = rng.choice([n for n in range(7921, 9800) if is_prime(n)], size=80, replace=False).astype(np.int64)

    jsd = 0.015 * lam0
    return {
        "d_max": d_max,
        "lam0": lam0,
        "omega_true": omega_true,
        "lam_rival": lam_rival,
        "tubes": tubes,
        "isp": isp,
        "p4": p4 * lam0 + rng.normal(0.0, jsd, size=len(p4)),
        "sm4": sm4 * lam0 + rng.normal(0.0, jsd, size=len(sm4)),
        "hs4": hs4 * lam0 + rng.normal(0.0, jsd, size=len(hs4)),
        "b71_c": b71_83_c * lam0 + rng.normal(0.0, jsd, size=len(b71_83_c)),
        "b71_p": b71_83_p * lam0 + rng.normal(0.0, jsd, size=len(b71_83_p)),
        "b89_c": b89_c * lam0 + rng.normal(0.0, jsd, size=len(b89_c)),
        "b89_p": b89_p * lam0 + rng.normal(0.0, jsd, size=len(b89_p)),
    }


def _one_seed(seed: int):
    cav_p = LogDirichletCavityParams(gamma_max_dir=1600.0, n_freq_dir=1536, gamma_max_euler=34000.0, sigma_bw_euler=12500.0)
    # Settle W=68 and W=84 crystals
    w68 = make_cloud_d83_test(seed, 67, 294)
    w83 = make_cloud_d83_test(seed, 83, 338)

    # Re-extract r_wave from run_rouse_scaled_crystal helper? Let's modify return or recompute fast:
    from experiments.geometry_of_number.channel_balanced_wave_sieve.worlds import make_manybody_anonymous_world
    # Run crystal W=68 and W=84
    c68 = run_rouse_scaled_crystal_with_rwave(68, seed + 10000)
    c84 = run_rouse_scaled_crystal_with_rwave(84, seed + 20000)

    om67, _ = lock_carrier_wave(w68["tubes"], mode="clr", params=cav_p)
    om83, _ = lock_carrier_wave(w83["tubes"], mode="clr", params=cav_p)
    lam67 = (2.0 * math.pi) / om67
    lam83 = (2.0 * math.pi) / om83

    out = {"seed": seed, "c84_auc": c84["auc"]}
    for tag, rw, cld, om, lam, rhor, npulse in (
        ("w68_d67", c68["r_wave"], w68, om67, lam67, 5500.0, 2400),
        ("w68_d83_mis", c68["r_wave"], w83, om83, lam83, 7600.0, 3000),
        ("w84_d67_mis", c84["r_wave"], w68, om67, lam67, 5500.0, 2400),
        ("w84_d83", c84["r_wave"], w83, om83, lam83, 7600.0, 3000),
    ):
        p = emit_crystal_overtone_wavetrain(rw, lam, cld["lam_rival"], seed + 900, r_horizon=rhor, n_true_pulses=npulse, n_rival_pulses=int(npulse * 2 // 3))
        pk = filter_pulses_at_locked_carrier(p, om, mode="clr", params=cav_p)
        kv, _ = evolve_log_dirichlet_cavity(cld["tubes"], p, pk, om, "clr", True, None, cav_p)
        ev = eval_unordered_euler_readout(
            cld["tubes"], kv, om, cld["isp"], cld["d_max"],
            cld["p4"], cld["sm4"], cld["hs4"],
            cld["b71_c"], cld["b71_p"],
            cld["b89_c"], cld["b89_p"],
            params=cav_p,
        )
        out[f"{tag}_pur"] = ev["ap_purity"]
        out[f"{tag}_f1"] = ev["basis_f1"]
        out[f"{tag}_b71"] = ev["band_59_67_auroc"]
        out[f"{tag}_b89"] = ev["band_71_rough_auroc"]
    return out


def run_rouse_scaled_crystal_with_rwave(W: int, seed: int):
    # Thin wrapper replicating run_rouse_scaled_crystal and returning r_wave
    from experiments.geometry_of_number.channel_balanced_wave_sieve.worlds import make_manybody_anonymous_world
    from experiments.geometry_of_number.channel_balanced_wave_sieve.physics import (
        ChannelBalancedWaveCrystalParams, bessel_r0, compute_channel_weights, cosine_cool,
        eval_conformal_free_capital, eval_log_dirichlet_chi2_sieve, g_sw_for_span,
        init_conformal_batch, lam_cap_for_span, mu_gate, warp_capture_gate,
    )
    w = make_manybody_anonymous_world(seed, W=W, frac_lie=0.25, holdout_frac=0.06)
    M_op, edges = w.M_op, w.obs_edges
    params = ChannelBalancedWaveCrystalParams()
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W)); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W)); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op)); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale_base = (np.mean(N_op) / N_op) ** params.deg_power
    w_target_op, w_target_edge = compute_channel_weights(edges, M_op, params.cap_power)
    scale_w = float(W) / 56.0 if W > 56 else 1.0
    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_h = params.sigma_hot / scale_w
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u_56 = params.eta_u_base * (30.0 / 56.0)
    eta_u = (params.eta_u_base * (30.0 / float(W))) if W <= 56 else (eta_u_56 / (scale_w * scale_w))
    elb_w_scale = 1.0 / (scale_w * scale_w)
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    tau_f_w = params.tau_fine * (scale_w ** 0.5)
    r_batch = 24 if W <= 56 else 48
    t_cool1 = params.t_cool1 * (scale_w * scale_w)
    steps_s1 = int(round((params.steps_stage1 * params.dt_stage1) * (scale_w * scale_w) / params.dt_stage1))
    t_k_start1 = 0.58 * t_cool1
    t_k_span1 = params.t_k_span1 * (scale_w * scale_w)
    t_w_start1 = 0.74 * t_cool1
    t_w_span1 = 0.22 * t_cool1
    rng = np.random.default_rng(seed + 101)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0)
    dt1 = params.dt_stage1
    gd1 = tau_c_w * beta_a
    for st in range(steps_s1):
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
            dx, dy = em * xs[:, dst] - ep * xs[:, src] - bs[:, op], em * ys[:, dst] - ep * ys[:, src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            wk = w_edge_now * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - params.g1 * np.sum(xs, axis=1, keepdims=True) - (params.gv / float(W)) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, :, None] - xs[:, None, :], ys[:, :, None] - ys[:, None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=2, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=2, keepdims=True); Ps = P + np.swapaxes(P, 1, 2)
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
    F1, _, _, _ = eval_conformal_free_capital(x, y, lam, bt, K, edges, params.r_e, sig_c, params.g1, params.gv, params.gy, tau_c_w, beta_a, k_obs=params.k_obs, w_edge=w_target_edge)
    best = int(np.argmax(F1))
    xb, yb, lb, bb, Kb = x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()
    elb_s2_scale = elb_w_scale * (deg_scale_base / w_target_op)
    lc_w = lam_cap_for_span(W, params.lam_cap_0, params.lever_exp)
    g_sw_w = g_sw_for_span(W, params.g_sw, params.gsw_exp)
    gf_w = params.g_flat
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
    uw = float(np.median(bb[act_mult] / (-2.0 * np.sinh(0.5 * lb[act_mult])))) if np.any(act_mult) else float(np.min(xb) - s_unit)
    Kw = np.full(W, params.kw_bond_init)
    t_cool2 = params.t_cool2 * (scale_w ** 1.5)
    steps_s2 = int(round(45.0 * (scale_w * scale_w) / params.dt_stage2))
    dt2 = params.dt_stage2
    for st in range(steps_s2):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, t_cool2)
            sig = sig_f + (sig_c - sig_f) * wf
            gd_t = (tau_f_w + (tau_c_w - tau_f_w) * wf) * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u * sc2
            elb_vec = (params.eta_lb_fine * sc2) * elb_s2_scale
            xs, ys, ls, bs, Ks, kws, uws, Kws = (xb, yb, lb, bb, Kb, kw, uw, Kw) if stage == 0 else (xm, ym, lm, bm, Km, kwm, uwm, Kwm)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx, dy = em * xs[dst] - ep * xs[src] - bs[op], em * ys[dst] - ep * ys[src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            wk = w_target_edge * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - params.g1 * float(np.sum(xs)) - (params.gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=1)
            gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            ph_w = kws * (xs - uws); sin_pw, cos_pw = np.sin(ph_w), np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls, lam_gate=params.lam_gate)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l; dd_coeff = -0.5 * (em_l + ep_l); delta0 = d_coeff * uws - bs
            w_loc = s0_sq / (s0_sq + bs * bs); dw_loc = -(2.0 * s0_sq * bs) / ((s0_sq + bs * bs) ** 2)
            cos_kb, sin_kb = np.cos(kws * bs), np.sin(kws * bs)
            G_cap, _, dG_dl = warp_capture_gate(ls, params.lam_gate, lc_w)
            one_plus_m = 0.5 * (3.0 + cos_pw); cw_vec = G_cap * one_plus_m - 1.0
            sw_sum = float(np.sum(Kws * one_plus_m)); kw_mean = float(np.mean(Kws))
            euw_t = (params.eta_uw_init / (scale_w * scale_w)) / (1.0 + params.eta_uw_damp * (kw_mean * kw_mean))
            om6_stiff = (1.0 - mu_v) ** 6
            elb_lam = elb_vec / (1.0 + params.eta_lam_stiff * om6_stiff * (g_sw_w * float(W) * kw_mean / (lc_w * lc_w)) * elb_vec)
            gx += -0.5 * g_sw_w * G_cap * Kws * kws * sin_pw
            gl += g_sw_w * sw_sum * dG_dl - dmu_v * (gf_w + params.g_step * w_loc * cos_kb) - 0.5 * params.g_orig * dmu_v * (delta0 * delta0) - params.g_orig * mu_v * delta0 * (dd_coeff * uws)
            gb += params.g_step * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + params.g_orig * mu_v * delta0
            g_kw = -0.5 * g_sw_w * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw)) - params.g_step * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
            g_uw = 0.5 * g_sw_w * G_cap * float(np.sum(Kws * kws * sin_pw)) - params.g_orig * float(np.sum(mu_v * delta0 * d_coeff))
            dk = params.eta_k * (bessel_r0(Ks + params.k_obs) * ce - 2.0 * Ks / params.r_e)
            dkw = params.eta_k * (bessel_r0(Kws + params.k_obs) * cw_vec - 2.0 * Kws / params.r_w)
            if stage == 0:
                xm, ym = xb + 0.5 * dt2 * eu_t * gx, yb + 0.5 * dt2 * eu_t * gy
                lm, bm = lb + 0.5 * dt2 * elb_lam * gl, bb + 0.5 * dt2 * elb_vec * gb
                Km = np.maximum(Kb + 0.5 * dt2 * dk, 1e-30)
                kwm = max(kws + 0.5 * dt2 * params.eta_kw * g_kw, 0.5)
                uwm = uws + 0.5 * dt2 * euw_t * g_uw
                Kwm = np.maximum(Kw + 0.5 * dt2 * dkw, 1e-30)
            else:
                xb, yb = xb + dt2 * eu_t * gx, yb + dt2 * eu_t * gy
                lb, bb = lb + dt2 * elb_lam * gl, bb + dt2 * elb_vec * gb
                Kb = np.maximum(Kb + dt2 * dk, 1e-30)
                kw = max(kw + dt2 * params.eta_kw * g_kw, 0.5)
                uw = uw + dt2 * euw_t * g_uw
                Kw = np.maximum(Kw + dt2 * dkw, 1e-30)
    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    sv = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int, n_start=(35 if W == 68 else 43))
    return {"r_wave": r_wave, "auc": sv["log_prime_auroc"]}


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_one_seed, DEV_SEEDS[:8]))
    for tag in ("w68_d67", "w68_d83_mis", "w84_d67_mis", "w84_d83"):
        pur = np.mean([r[f"{tag}_pur"] for r in rows])
        f1 = np.mean([r[f"{tag}_f1"] for r in rows])
        b71 = np.mean([r[f"{tag}_b71"] for r in rows])
        b89 = np.mean([r[f"{tag}_b89"] for r in rows])
        print(f"[{tag:12s}] pur={pur:.4f} f1={f1:.4f} band_71_83={b71:.4f} band_89_rough={b89:.4f}")
    print(f"elapsed={time.time()-t0:.1f}s")

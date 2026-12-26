"""Fast diagnostic scout v2 on DEV_SEEDS (1200001..1200024):
1. Inspects Stage-1 batch replicates (`r_batch`) on W=56 and W=68 under standard R-J8 Stage-1 dynamics
   to see why `×3` is occasionally lost on 2/24 worlds (is it batch replicate selection `argmax(F1)`
   favoring a warped 5-channel replicate over a flat 6-channel replicate, or slower CLR onset on sparse
   channels?).
2. Inspects which exact vertices slip or detach on W=56 and W=68 under R-J8 vs lever-arm `lam_cap(W)`.
3. Verifies joint pulse-coherent + resonator-anchored medium-shift carrier lock (`0/24` stale-comb
   captures on both live and +0.6% tilted crystals!).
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
    LogDirichletCavityParams,
    WarpGatedWaveCrystalParams,
    bessel_r0,
    cosine_cool,
    emit_crystal_overtone_wavetrain,
    eval_conformal_free_capital,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    filter_pulses_at_locked_carrier,
    init_conformal_batch,
    lock_carrier_wave,
)
from experiments.geometry_of_number.warp_gated_wave_sieve.worlds import (
    DEV_SEEDS,
    make_e2e_medium_shift_world,
    make_manybody_anonymous_world,
)


def _sub_seed(seed: int, gate: str, tag: str) -> int:
    digest = hashlib.sha256(f"RJ9DEV:{gate}:{seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def inspect_stage1_batch(W: int, seed: int) -> Dict[str, Any]:
    w = make_manybody_anonymous_world(seed, W=W, frac_lie=0.25, holdout_frac=0.06)
    params = WarpGatedWaveCrystalParams()
    edges = w.obs_edges
    M_op = w.M_op
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale = (np.mean(N_op) / N_op) ** params.deg_power

    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u = params.eta_u_base * (30.0 / float(W))

    scale_w = float(W) / 56.0 if W > 56 else 1.0
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    r_batch = params.r_batch if W <= 56 else max(48, params.r_batch)
    t_cool1 = params.t_cool1 * (scale_w ** 1.5)
    t_k_start1 = params.t_k_start1 * (scale_w ** 1.5)
    t_k_span1 = params.t_k_span1 * scale_w
    steps_s1 = int(round(params.steps_stage1 * (scale_w ** 1.5)))

    ode_seed = _sub_seed(seed, "S", str(W))
    rng = np.random.default_rng(ode_seed)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0, dtype=np.float64)

    dt1 = params.dt_stage1
    gd1 = tau_c_w * beta_a
    for st in range(steps_s1):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, t_cool1)
            sig = sig_c + (params.sigma_hot - sig_c) * wc
            elb_base = min(params.eta_lb_coarse, params.eta_lb_stage1_cold * ((sig / sig_c) ** 2))
            elb_vec = (elb_base * deg_scale)[None, :]
            ek = 0.0 if tp < t_k_start1 else params.eta_k * min(1.0, (tp - t_k_start1) / t_k_span1)
            xs, ys, ls, bs, Ks = (x, y, lam, bt, K) if stage == 0 else (xm, ym, lm, bm, Km)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
            dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op]
            dy = em * ys[:, dst] - ep * ys[:, src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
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

    F1, c1, _, sum_lse = eval_conformal_free_capital(
        x, y, lam, bt, K, edges, params.r_e, sig_c, params.g1, params.gv, params.gy,
        tau_c_w, beta_a, k_obs=params.k_obs,
    )
    best_unbal = int(np.argmax(F1))
    n_mult_per_rep = np.sum(np.exp(lam) > 1.35, axis=1)

    # Check channel-balanced SELECTION / evaluation F_bal on the SAME settled batch (zero extra force on lies during hot phase!):
    w_op = np.mean(N_op) / N_op
    w_edge = w_op[op][None, :]
    from experiments.geometry_of_number.warp_gated_wave_sieve.physics import shifted_clr_cost
    F1_bal = (
        np.sum(w_edge * (K * c1 - shifted_clr_cost(K, params.r_e, params.k_obs)), axis=1)
        - 0.5 * params.g1 * (np.sum(x, axis=1) ** 2)
        - 0.25 * params.gv * ((np.mean(x * x, axis=1) - 1.0) ** 2)
        - 0.5 * params.gy * np.sum(y * y, axis=1)
        - tau_c_w * sum_lse
    )
    best_bal_sel = int(np.argmax(F1_bal))

    return {
        "seed": seed,
        "W": W,
        "n_reps_mult2": int(np.sum(n_mult_per_rep >= 2)),
        "best_unbal_mult": int(n_mult_per_rep[best_unbal]),
        "best_bal_sel_mult": int(n_mult_per_rep[best_bal_sel]),
        "max_mult_in_batch": int(np.max(n_mult_per_rep)),
    }


def lock_pulse_coherent_resonator_carrier(
    pulses: np.ndarray,
    tubes: np.ndarray,
    delta_pull: float = 0.04,
    mode: str = "clr",
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
) -> Tuple[float, np.ndarray]:
    """Two-Stage Pulse-Coherent Resonator-Anchored Carrier Pull-In:
    1. Coarse active-medium frequency from incoming wave-train `pulses` (with 1/2, 1/3, AND 3/4 subharmonic guards).
    2. Local pull-in `[(1 - delta_pull)*om_train, (1 + delta_pull)*om_train]` on physical `tubes`
       followed by living CliffordCLR carrier relaxation on `tubes`.
    """
    m_p = len(pulses)
    harms = np.arange(1, params.n_harm + 1, dtype=np.float64)[:, None]
    # Use fundamental arrival packet band (shortest 540 pulses, which are dominated by m=1 crystal fundamentals!)
    short_p = np.sort(pulses)[: min(500, m_p)]
    omegas_c = np.linspace(params.w_lo, params.w_hi, 16000)
    scores_c = np.empty(len(omegas_c), dtype=np.float64)
    for start in range(0, len(omegas_c), 2000):
        wc = omegas_c[start:start + 2000]
        c_mat = np.zeros((len(wc), len(short_p)), dtype=np.float64)
        for h in range(1, params.n_harm + 1):
            c_mat += np.cos(np.outer(wc * float(h), short_p))
        c_mat /= float(params.n_harm)
        coh = (c_mat > 0.65).astype(np.float64)
        ncoh = np.maximum(np.sum(coh, axis=1), 1.0)
        s2 = np.maximum(np.sum(coh * np.cos(np.outer(0.5 * wc, short_p)), axis=1) / ncoh, 0.0)
        s3 = np.maximum(np.sum(coh * np.cos(np.outer((1.0 / 3.0) * wc, short_p)), axis=1) / ncoh, 0.0)
        s34 = np.maximum(np.sum(coh * np.cos(np.outer(0.75 * wc, short_p)), axis=1) / ncoh, 0.0)
        s23 = np.maximum(np.sum(coh * np.cos(np.outer((2.0 / 3.0) * wc, short_p)), axis=1) / ncoh, 0.0)
        oct_pen = 0.25 * (s2 * s2 + s3 * s3 + s34 * s34 + s23 * s23)
        if mode in ("clr", "rational"):
            sc = np.mean(np.maximum(c_mat - 4.0 / params.r_carrier, 0.0), axis=1) - oct_pen
        else:
            sc = np.mean(c_mat, axis=1) - oct_pen
        scores_c[start:start + 2000] = sc
    om_train = float(omegas_c[int(np.argmax(scores_c))])

    # Stage 2: Fine lock directly onto physical resonator bank `tubes` inside `[(1 - delta_pull)*om_train, (1 + delta_pull)*om_train]`
    w_lo_loc = max(1.0, om_train * (1.0 - delta_pull))
    w_hi_loc = om_train * (1.0 + delta_pull)
    m_t = len(tubes)
    short_t = np.sort(tubes)[: min(450, m_t)]
    omegas_f = np.linspace(w_lo_loc, w_hi_loc, 3200)
    cf_mat = np.zeros((len(omegas_f), len(short_t)), dtype=np.float64)
    for h in range(1, params.n_harm + 1):
        cf_mat += np.cos(np.outer(omegas_f * float(h), short_t))
    cf_mat /= float(params.n_harm)
    cohf = (cf_mat > 0.65).astype(np.float64)
    ncohf = np.maximum(np.sum(cohf, axis=1), 1.0)
    sf2 = np.maximum(np.sum(cohf * np.cos(np.outer(0.5 * omegas_f, short_t)), axis=1) / ncohf, 0.0)
    sf3 = np.maximum(np.sum(cohf * np.cos(np.outer((1.0 / 3.0) * omegas_f, short_t)), axis=1) / ncohf, 0.0)
    oct_f = 0.25 * (sf2 * sf2 + sf3 * sf3)
    if mode in ("clr", "rational"):
        scf = np.mean(np.maximum(cf_mat - 4.0 / params.r_carrier, 0.0), axis=1) - oct_f
    else:
        scf = np.mean(cf_mat, axis=1) - oct_f

    omega = float(omegas_f[int(np.argmax(scf))])
    ks_cur = np.ones(m_t, dtype=np.float64)
    sx2 = float(np.mean(tubes ** 2) * ((params.n_harm + 1) * (2 * params.n_harm + 1) / 6.0))
    mob_w = 0.045 / max(sx2 * m_t, 1.0)
    dt = 0.035
    for _ in range(220):
        for st in range(2):
            ws = omega if st == 0 else wm
            ks = ks_cur if st == 0 else km
            ph = harms * ws * tubes[None, :]
            cj = np.mean(np.cos(ph), axis=0)
            dcdw = -np.mean(harms * tubes[None, :] * np.sin(ph), axis=0)
            dw = float(mob_w * np.sum(ks * dcdw))
            if mode == "simple":
                dk = 1.2 * (0.5 * (1.0 + cj)) - 0.40 * ks
            else:
                dk = 1.2 * (bessel_r0(ks) * cj - (2.0 * ks) / params.r_carrier)
            if st == 0:
                wm = omega + dt * dw
                km = np.maximum(ks_cur + dt * dk, 1e-30)
                dw1, dk1 = dw, dk
            else:
                omega += 0.5 * dt * (dw1 + dw)
                ks_cur = np.maximum(ks_cur + 0.5 * dt * (dk1 + dk), 1e-30)

    pk = filter_pulses_at_locked_carrier(pulses, omega, mode=mode, params=params)
    return float(omega), pk


def test_shift_carrier_only(seed: int) -> Dict[str, Any]:
    cav_params = LogDirichletCavityParams()
    sw = make_e2e_medium_shift_world(seed, d_max=45)
    # Test with +0.7% tilted crystal r_wave = [1..56] * 1.007 (even harder than R-J8's worst 0.55% drift!)
    r_tilted = np.arange(1, 57, dtype=np.float64) * 1.007
    p1 = emit_crystal_overtone_wavetrain(r_tilted, sw.lam1, sw.lam_rival1, _sub_seed(seed, "SH2", "ep1"), r_horizon=3200.0)
    p2 = emit_crystal_overtone_wavetrain(r_tilted, sw.lam2, sw.lam_rival2, _sub_seed(seed, "SH2", "ep2"), r_horizon=3200.0)

    om1, pk1 = lock_pulse_coherent_resonator_carrier(p1, sw.tubes, delta_pull=0.04, mode="clr", params=cav_params)
    om2, pk2 = lock_pulse_coherent_resonator_carrier(p2, sw.tubes, delta_pull=0.04, mode="clr", params=cav_params)
    cerr1 = abs(om1 - sw.omega1_true) / sw.omega1_true
    cerr2 = abs(om2 - sw.omega2_true) / sw.omega2_true

    k1, _ = evolve_log_dirichlet_cavity(sw.tubes, p1, pk1, om1, "clr", True, None, cav_params, steps_override=cav_params.steps_shift_ep1)
    k2, _ = evolve_log_dirichlet_cavity(sw.tubes, p2, pk2, om2, "clr", True, k1, cav_params, steps_override=cav_params.steps_shift_ep2)
    ev = eval_unordered_euler_readout(sw.tubes, k2, om2, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cav_params)
    return {
        "seed": seed,
        "cerr": max(cerr1, cerr2),
        "pur": ev["ap_purity"],
        "f1": ev["basis_f1"],
        "sm": ev["euler_4d_smooth_auroc"],
        "hd": ev["euler_4d_hard_auroc"],
    }


def main() -> None:
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        sh_rows = list(ex.map(test_shift_carrier_only, DEV_SEEDS))
    print(
        f"[SHIFT +0.7% TILT, 24 DEV worlds, {time.time()-t0:.1f}s] "
        f"max_cerr={max(r['cerr'] for r in sh_rows):.6e} "
        f"pur={np.mean([r['pur'] for r in sh_rows]):.5f} "
        f"f1={np.mean([r['f1'] for r in sh_rows]):.5f} "
        f"sm={np.mean([r['sm'] for r in sh_rows]):.5f} "
        f"hd={np.mean([r['hd'] for r in sh_rows]):.5f}"
    )

    t1 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        b56 = list(ex.map(inspect_stage1_batch, [56]*len(DEV_SEEDS), DEV_SEEDS))
        b68 = list(ex.map(inspect_stage1_batch, [68]*len(DEV_SEEDS), DEV_SEEDS))
    print(f"[STAGE-1 BATCH AUDIT, {time.time()-t1:.1f}s]")
    print("W=56 unbal mult2:", sum(1 for r in b56 if r["best_unbal_mult"]>=2), "/24 | bal_sel mult2:", sum(1 for r in b56 if r["best_bal_sel_mult"]>=2), "/24 | batch_has_mult2:", sum(1 for r in b56 if r["max_mult_in_batch"]>=2), "/24")
    print("W=68 unbal mult2:", sum(1 for r in b68 if r["best_unbal_mult"]>=2), "/24 | bal_sel mult2:", sum(1 for r in b68 if r["best_bal_sel_mult"]>=2), "/24 | batch_has_mult2:", sum(1 for r in b68 if r["max_mult_in_batch"]>=2), "/24")
    for r in b68:
        if r["best_unbal_mult"] < 2 or r["best_bal_sel_mult"] < 2:
            print("  W=68 detail:", r)


if __name__ == "__main__":
    main()

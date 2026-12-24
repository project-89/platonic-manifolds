"""DEV Scout v7 (Vectorized Fast Check): D_max=53 (D_max^2=2809), N_true=4500, General + Cop30 4-Digit Panels + Shift."""
from __future__ import annotations

import math
import time
import numpy as np
from experiments.geometry_of_number.living_wave_sieve_dev.scout_wave_sieve_v6 import (
    airy_pos,
    airy_zero_dc,
    auroc_scores,
    bessel_r0,
    is_prime,
    lock_carrier,
    prime_factors_le,
    smallest_prime_factor,
)


def evolve_irises_fast(
    tubes: np.ndarray,
    pulses: np.ndarray,
    pulse_k: np.ndarray,
    omega_est: float,
    mode: str = "clr",
    cascade: bool = True,
    k_init: np.ndarray | None = None,
    k_obs_seed: float = 0.004,
    gamma_car: float = 0.965,
    gamma_sub: float = 0.975,
    r_cav: float = 46.0,  # 4/r = 0.0870 < Mertens_53 = 0.1385 (clean gap above 0.00 composites!)
    alpha_abs: float = 3.5,
) -> np.ndarray:
    n_cav = len(tubes)
    k = np.full(n_cav, 1.0, dtype=np.float64) if k_init is None else k_init.copy()
    if mode == "frozen":
        return k

    q_car = airy_pos(omega_est * tubes, gamma_car)
    # Keep only carrier-weighted active pulses for speed (pulses with pulse_k > 1e-4)
    w_all = pulse_k / max(float(np.sum(pulse_k)), 1e-12)
    keep = w_all > (0.02 / len(pulses))
    p_act = pulses[keep]
    w_norm = w_all[keep]
    w_norm = w_norm / max(float(np.sum(w_norm)), 1e-12)

    th_sub = 2.0 * np.pi * (p_act[None, :] / tubes[:, None])
    res_pos = airy_pos(th_sub, gamma_sub)
    res_ac = airy_zero_dc(th_sub, gamma_sub)
    q_res_pos = q_car[:, None] * res_pos
    q_res_ac = q_car[:, None] * res_ac
    inv_rho = np.minimum((2.0 * np.pi) / np.maximum(omega_est * tubes, 1e-6), 1.0)

    eta_cav = 0.125 * r_cav  # 2*eta/r = 0.25
    tau_simple = 4.0         # 1/tau = 0.25
    dt = 0.15
    n_steps = 480            # T = 72.0 -> 18 lifetimes!

    def get_cp(kv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not cascade:
            cr = (q_res_ac @ w_norm) / np.maximum(inv_rho, 1e-3)
            pr = (q_res_pos @ w_norm) / np.maximum(inv_rho, 1e-3)
            return np.clip(cr, -1.0, 1.0), np.clip(pr, 0.0, 1.0)
        amp = np.ones(len(p_act), dtype=np.float64)
        cv = np.empty(n_cav, dtype=np.float64)
        pv = np.empty(n_cav, dtype=np.float64)
        ag = 1.0 - np.exp(-alpha_abs * kv)
        for a in range(n_cav):
            if q_car[a] < 0.015 and kv[a] < 0.05:
                # Tiny fast-path check? Better NO branch shortcuts — compute exact float64!
                pass
            dn = max(float(inv_rho[a]), 1e-3)
            aw = w_norm * amp
            cv[a] = max(min(float(np.dot(q_res_ac[a], aw) / dn), 1.0), -1.0)
            pv[a] = min(float(np.dot(q_res_pos[a], aw) / dn), 1.0)
            if ag[a] * q_car[a] > 1e-9:
                amp = amp * np.maximum(1.0 - ag[a] * q_res_pos[a], 0.0)
        return cv, pv

    def rhs(kv: np.ndarray) -> np.ndarray:
        cv, pv = get_cp(kv)
        if mode == "clr":
            return eta_cav * (bessel_r0(kv + k_obs_seed) * cv - 2.0 * kv / r_cav)
        elif mode == "clr_unshifted":
            return eta_cav * (bessel_r0(kv) * cv - 2.0 * kv / r_cav)
        elif mode == "simple_pos":
            return 1.0 * pv - kv / tau_simple
        elif mode == "simple_ac":
            return 1.0 * np.maximum(cv, 0.0) - kv / tau_simple
        elif mode == "rational":
            ke = kv + k_obs_seed
            return eta_cav * (ke / (2.0 + ke)) * cv - 2.0 * kv / r_cav
        else:
            raise ValueError(mode)

    fl = 1e-30 if mode == "clr_unshifted" else 0.0
    for _ in range(n_steps):
        dk1 = rhs(k)
        km = np.maximum(k + dt * dk1, fl)
        dk2 = rhs(km)
        k = np.maximum(k + 0.5 * dt * (dk1 + dk2), fl)
    return k


def eval_hardware(
    tubes: np.ndarray,
    kv: np.ndarray,
    tlab: np.ndarray,
    p_pulses: np.ndarray,
    ch_pulses: np.ndarray,
    gen_comp_pulses: np.ndarray,
    gen_comp_ints: np.ndarray,
    d_max: int,
    gamma_sub: float = 0.975,
) -> dict:
    """Passive hardware readout (carrier OFF!):
      1. Coprime-to-30 4-digit P vs C_hard (spf >= 17) wave-silence AUROC
      2. General 4-digit composites [1001..D_max^2) Exact Prime-Factor Set Recovery & SPF!"""
    sil_p = -np.sum(kv[:, None] * airy_pos(2.0 * np.pi * (p_pulses[None, :] / tubes[:, None]), gamma_sub), axis=0)
    w_ch = kv[:, None] * airy_pos(2.0 * np.pi * (ch_pulses[None, :] / tubes[:, None]), gamma_sub)
    sil_ch = -np.sum(w_ch, axis=0)
    auc_ph = auroc_scores(sil_p, sil_ch)

    # General 4-digit composite prime-factor spectroscopy!
    w_gc = kv[:, None] * airy_pos(2.0 * np.pi * (gen_comp_pulses[None, :] / tubes[:, None]), gamma_sub)
    # First hit along chirped waveguide (shortest ringing tube >= 30% of max tube response) = SPF!
    peaks = np.maximum(np.max(w_gc, axis=0, keepdims=True), 1e-12)
    ring = w_gc >= (0.25 * peaks)

    spf_hits, exact_pf, jacc_sum = 0, 0, 0.0
    n_gc = len(gen_comp_ints)
    for j, nv in enumerate(gen_comp_ints):
        r_idx = np.where(ring[:, j])[0]
        if len(r_idx) > 0 and tlab[r_idx[0]] == smallest_prime_factor(int(nv)):
            spf_hits += 1
        true_pf = prime_factors_le(int(nv), d_max)
        pred_pf = set(int(tlab[a]) if tlab[a] > 0 else -(int(a) + 1) for a in r_idx)
        jacc_sum += len(true_pf & pred_pf) / max(len(true_pf | pred_pf), 1)
        if pred_pf == true_pf:
            exact_pf += 1

    return {
        "auc_ph": auc_ph,
        "spf": spf_hits / n_gc,
        "pf_jacc": jacc_sum / n_gc,
        "pf_exact": exact_pf / n_gc,
    }


def main() -> None:
    t0 = time.time()
    d_max = 53  # 16 primes up to 53; D_max^2 = 2809 (covers 4-digit [1001..2808]!)
    for seed in [1200001, 1200002, 1200003]:
        rng = np.random.default_rng(seed)
        lam0 = float(rng.uniform(1.45, 2.55))
        w_true = 2.0 * math.pi / lam0
        lam_riv = lam0 * float(rng.choice([math.sqrt(2.0) * 0.79, math.pi / 2.41]))

        int_r = np.arange(2, d_max + 1, dtype=np.float64)  # 16 primes + 36 composites
        def_r = np.concatenate([
            np.arange(2, 52, dtype=np.float64) + 0.5,
            np.arange(2, 52, dtype=np.float64) + 0.25,
            np.arange(2, 52, dtype=np.float64) + 0.75,
            rng.uniform(2.03, d_max - 0.03, size=98),
        ])
        all_r = np.concatenate([int_r, def_r])  # 300 unlabeled physical tubes
        isp = np.array([bool(r == int(r) and is_prime(int(r))) for r in all_r])
        tlab = np.array([int(r) if r == int(r) else -1 for r in all_r])
        ord_i = np.argsort(all_r)
        all_r, isp, tlab = all_r[ord_i], isp[ord_i], tlab[ord_i]
        tubes = all_r * lam0

        # Unseen 4-digit [1001..2808] test sets:
        p_pool = [n for n in range(1001, d_max * d_max) if is_prime(n)]
        ch_pool = [n for n in range(1001, d_max * d_max) if (not is_prime(n)) and smallest_prime_factor(n) >= 17]
        # General 4-digit composites whose ALL prime factors are <= d_max (rich multi-factor numbers like 1050, 1260, 1365, 2310, 1575, 1849...)
        gc_pool = [
            n for n in range(1001, d_max * d_max)
            if (not is_prime(n)) and max(prime_factors_le(n, n)) <= d_max
        ]
        tp = rng.choice(p_pool, size=100, replace=False)
        tch = rng.choice(ch_pool, size=min(100, len(ch_pool)), replace=False)
        tgc = rng.choice(gc_pool, size=150, replace=False)
        held = set(int(x) for x in np.concatenate([tp, tch, tgc]))

        tr_pool = np.array([n for n in range(2, 7500) if n not in held], dtype=np.int64)
        jsd = 0.02 * lam0
        n_tr, n_lie = 4200, 2800  # 40% structured rival-comb lies!
        tr_p = np.concatenate([
            rng.choice(tr_pool, size=n_tr, replace=True) * lam0,
            rng.integers(2, 7500, size=n_lie) * lam_riv,
        ]) + rng.normal(0.0, jsd, size=n_tr + n_lie)
        rng.shuffle(tr_p)

        p_pulses = tp * lam0 + rng.normal(0.0, jsd, size=len(tp))
        ch_pulses = tch * lam0 + rng.normal(0.0, jsd, size=len(tch))
        gc_pulses = tgc * lam0 + rng.normal(0.0, jsd, size=len(tgc))

        print(f"\n--- Seed {seed} | lam0={lam0:.4f} | 300 tubes (16 primes, 36 comp, 248 defect) | elapsed={time.time()-t0:.1f}s ---")
        for name, car_m, cav_m, casc in [
            ("living_clr", "clr", "clr", True),
            ("no_cascade_clr", "clr", "clr", False),
            ("frozen_uniform", "clr", "frozen", True),
            ("simple_leaky_pos", "simple", "simple_pos", True),
            ("simple_leaky_ac", "simple", "simple_ac", True),
            ("fft_plus_simple_pos", "fft", "simple_pos", True),
            ("rational_pade_twin", "rational", "rational", True),
        ]:
            we, kc = lock_carrier(tr_p, mode=car_m)
            kv = evolve_irises_fast(tubes, tr_p, kc, we, mode=cav_m, cascade=casc)
            b_auc = auroc_scores(kv[isp], kv[~isp])
            pur = float(np.sum(kv[isp]) / max(np.sum(kv), 1e-30))
            act = kv > 0.25
            tp_c, fp_c, fn_c = int(np.sum(act & isp)), int(np.sum(act & (~isp))), int(np.sum((~act) & isp))
            f1 = (2.0 * tp_c) / max(2 * tp_c + fp_c + fn_c, 1)
            ev = eval_hardware(tubes, kv, tlab, p_pulses, ch_pulses, gc_pulses, tgc, d_max)
            print(
                f"  {name:20s} | dw/w={abs(we-w_true)/w_true:.1e} | basis_AUC={b_auc:.4f} pur={pur:.4f} F1={f1:.4f} ({tp_c}/16 P, {fp_c} FP) "
                f"| P/Chd={ev['auc_ph']:.4f} | SPF={ev['spf']:.4f} | PF_Jacc={ev['pf_jacc']:.4f} PF_Exact={ev['pf_exact']:.4f}"
            )


if __name__ == "__main__":
    main()

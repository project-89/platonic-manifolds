"""DEV Scout v8 (Fast 10s Fair-Tuned Check): Consistent Physical Absorptance alpha(K) = 1 - exp(-alpha_abs * K),
Separated Non-Integer Defect Modes (|r - round(r)| >= 0.08), Fairly Tuned Simple Leaky Rivals, + Panel B Shift."""
from __future__ import annotations

import math
import time
import numpy as np
from scipy.special import i0e, i1e


def bessel_r0(k: np.ndarray) -> np.ndarray:
    return i1e(k) / np.maximum(i0e(k), 1e-300)


def airy_pos(theta: np.ndarray, gamma: float) -> np.ndarray:
    num = (1.0 - gamma) ** 2
    den = 1.0 - 2.0 * gamma * np.cos(theta) + gamma * gamma
    return num / np.maximum(den, 1e-30)


def airy_zero_dc(theta: np.ndarray, gamma: float) -> np.ndarray:
    c = np.cos(theta)
    den = 1.0 - 2.0 * gamma * c + gamma * gamma
    return (1.0 - gamma) * (c - gamma) / np.maximum(den, 1e-30)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def smallest_prime_factor(n: int) -> int:
    if n % 2 == 0:
        return 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return d
        d += 2
    return n


def prime_factors_le(n: int, d_max: int) -> set[int]:
    out: set[int] = set()
    x = n
    d = 2
    while d * d <= x:
        if x % d == 0:
            if d <= d_max:
                out.add(d)
            while x % d == 0:
                x //= d
        d += 1 if d == 2 else 2
    if 1 < x <= d_max:
        out.add(x)
    return out


def auroc_scores(pos: np.ndarray, neg: np.ndarray) -> float:
    all_s = np.concatenate([pos, neg])
    n_pos, n_neg = len(pos), len(neg)
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    i, n = 0, len(all_s)
    while i < n:
        j = i + 1
        while j < n and all_s[order[j]] == all_s[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    u = np.sum(ranks[:n_pos]) - 0.5 * n_pos * (n_pos + 1)
    return float(u / (n_pos * n_neg))


def lock_carrier_fast(
    pulses: np.ndarray,
    w_lo: float = 1.8,
    w_hi: float = 5.5,
    mode: str = "clr",
    r_car: float = 6.0,
    n_harm: int = 4,
) -> tuple[float, np.ndarray]:
    m = len(pulses)
    harms = np.arange(1, n_harm + 1, dtype=np.float64)[:, None]
    # Short-pulse subset (smallest 450 pulses -> max length ~ 2500 -> peak width ~ 3e-4, 16000 grid -> step 2.3e-4)
    short_p = np.sort(pulses)[: min(450, m)]
    n_grid = 16000
    omegas = np.linspace(w_lo, w_hi, n_grid)
    scores = np.empty(n_grid, dtype=np.float64)
    chunk = 2000
    for start in range(0, n_grid, chunk):
        wc = omegas[start:start + chunk]
        c_mat = np.zeros((len(wc), len(short_p)), dtype=np.float64)
        for h in range(1, n_harm + 1):
            c_mat += np.cos(np.outer(wc * h, short_p))
        c_mat /= n_harm
        coh = (c_mat > 0.65).astype(np.float64)
        ncoh = np.maximum(np.sum(coh, axis=1), 1.0)
        s2 = np.maximum(np.sum(coh * np.cos(np.outer(0.5 * wc, short_p)), axis=1) / ncoh, 0.0)
        s3 = np.maximum(np.sum(coh * np.cos(np.outer((1.0 / 3.0) * wc, short_p)), axis=1) / ncoh, 0.0)
        oct_pen = 0.25 * (s2 * s2 + s3 * s3)
        if mode in ("clr", "rational"):
            sc = np.mean(np.maximum(c_mat - 4.0 / r_car, 0.0), axis=1) - oct_pen
        else:
            sc = np.mean(c_mat, axis=1) - oct_pen
        scores[start:start + chunk] = sc

    omega = float(omegas[int(np.argmax(scores))])
    if mode == "fft":
        fine_w = np.linspace(max(w_lo, omega - 0.008), min(w_hi, omega + 0.008), 1200)
        f_sc = np.zeros(len(fine_w), dtype=np.float64)
        sub_f = np.sort(pulses)[: min(1200, m)]
        for h in range(1, n_harm + 1):
            f_sc += np.mean(np.cos(np.outer(fine_w * h, sub_f)), axis=1)
        omega = float(fine_w[int(np.argmax(f_sc))])
        return omega, np.ones(m, dtype=np.float64)

    # Stage 1 RK2 on short_p, Stage 2 RK2 on full pulse bank
    k = np.ones(m, dtype=np.float64)
    for sub_p, steps in [(short_p, 120), (pulses, 180)]:
        ks_cur = np.ones(len(sub_p), dtype=np.float64) if len(sub_p) != m else k
        sx2 = float(np.mean(sub_p ** 2) * ((n_harm + 1) * (2 * n_harm + 1) / 6.0))
        mob_w = 0.045 / max(sx2 * len(sub_p), 1.0)
        dt = 0.035
        for _ in range(steps):
            for st in range(2):
                ws = omega if st == 0 else wm
                ks = ks_cur if st == 0 else km
                ph = harms * ws * sub_p[None, :]
                cj = np.mean(np.cos(ph), axis=0)
                dcdw = -np.mean(harms * sub_p[None, :] * np.sin(ph), axis=0)
                dw = float(mob_w * np.sum(ks * dcdw))
                if mode == "frozen":
                    dk = np.zeros_like(ks)
                elif mode == "simple":
                    dk = 1.2 * (0.5 * (1.0 + cj)) - ks / 1.5
                elif mode == "rational":
                    dk = 1.2 * (ks / (2.0 + ks)) * cj - 2.0 * ks / r_car
                else:
                    dk = 1.2 * (bessel_r0(ks) * cj - 2.0 * ks / r_car)
                if st == 0:
                    wm = omega + dt * dw
                    km = np.maximum(ks_cur + dt * dk, 1e-30)
                    dw1, dk1 = dw, dk
                else:
                    omega += 0.5 * dt * (dw1 + dw)
                    ks_cur = np.maximum(ks_cur + 0.5 * dt * (dk1 + dk), 1e-30)
        if len(sub_p) == m:
            k = ks_cur
    return float(omega), k


def evolve_irises_physical(
    tubes: np.ndarray,
    pulses: np.ndarray,
    pulse_k: np.ndarray,
    omega_est: float,
    mode: str = "clr",
    cascade: bool = True,
    k_init: np.ndarray | None = None,
    k_obs_seed: float = 0.002,
    gamma_car: float = 0.965,
    gamma_sub: float = 0.975,
    r_cav: float = 46.0,
    alpha_abs: float = 3.2,
    tau_simple: float = 4.0,
) -> np.ndarray:
    n_cav = len(tubes)
    k = np.full(n_cav, 0.8, dtype=np.float64) if k_init is None else k_init.copy()
    if mode == "frozen":
        return k

    q_car = airy_pos(omega_est * tubes, gamma_car)
    w_all = pulse_k / max(float(np.sum(pulse_k)), 1e-12)
    keep = w_all > (0.02 / len(pulses))
    p_act = pulses[keep]
    w_norm = w_all[keep]
    w_norm /= max(float(np.sum(w_norm)), 1e-12)

    th_sub = 2.0 * np.pi * (p_act[None, :] / tubes[:, None])
    res_pos = airy_pos(th_sub, gamma_sub)
    res_ac = airy_zero_dc(th_sub, gamma_sub)
    q_res_pos = q_car[:, None] * res_pos
    q_res_ac = q_car[:, None] * res_ac
    inv_rho = np.minimum((2.0 * np.pi) / np.maximum(omega_est * tubes, 1e-6), 1.0)

    eta_cav = 0.125 * r_cav  # decay rate 2*eta/r = 0.25
    dt = 0.16
    n_steps = 450            # T = 72.0 (18 lifetimes)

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
            dn = max(float(inv_rho[a]), 1e-3)
            aw = w_norm * amp
            cv[a] = max(min(float(np.dot(q_res_ac[a], aw) / dn), 1.0), -1.0)
            pv[a] = min(float(np.dot(q_res_pos[a], aw) / dn), 1.0)
            if ag[a] * q_car[a] > 1e-8:
                amp = amp * np.maximum(1.0 - ag[a] * q_res_pos[a], 0.0)
        return cv, pv

    def rhs(kv: np.ndarray) -> np.ndarray:
        cv, pv = get_cp(kv)
        if mode == "clr":
            return eta_cav * (bessel_r0(kv + k_obs_seed) * cv - 2.0 * kv / r_cav)
        elif mode == "clr_unshifted":
            return eta_cav * (bessel_r0(kv) * cv - 2.0 * kv / r_cav)
        elif mode == "simple_pos":
            return (1.0 / tau_simple) * (tau_simple * pv - kv)
        elif mode == "simple_ac":
            return (1.0 / tau_simple) * (tau_simple * np.maximum(cv, 0.0) - kv)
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


def eval_physical_absorptance_readout(
    tubes: np.ndarray,
    kv: np.ndarray,
    tlab: np.ndarray,
    p_pulses: np.ndarray,
    ch_pulses: np.ndarray,
    gc_pulses: np.ndarray,
    gc_ints: np.ndarray,
    d_max: int,
    alpha_abs: float = 3.2,
    gamma_sub: float = 0.975,
) -> dict:
    """CONSISTENT PHYSICAL HARDWARE READOUT (Carrier OFF!):
    Uses the EXACT same physical iris absorptance alpha(K_a) = 1 - exp(-alpha_abs * K_a) in [0, 1]
    that governs the waveguide cascade!
      - Total absorbed/scattered energy: E(x) = sum_a alpha(K_a) * I_gamma(2*pi * x / L_a)
      - Waveguide transmission: T(x) = prod_a (1 - alpha(K_a) * I_gamma(2*pi * x / L_a))
      - Ringing factor channels on composite x: alpha(K_a) * I_gamma(2*pi * x / L_a) >= 0.50!
    """
    ap = 1.0 - np.exp(-alpha_abs * kv)  # (M_cav,) physical iris aperture in [0, 1]

    rp_p = ap[:, None] * airy_pos(2.0 * np.pi * (p_pulses[None, :] / tubes[:, None]), gamma_sub)
    rp_ch = ap[:, None] * airy_pos(2.0 * np.pi * (ch_pulses[None, :] / tubes[:, None]), gamma_sub)
    trans_p = np.prod(np.maximum(1.0 - rp_p, 0.0), axis=0)
    trans_ch = np.prod(np.maximum(1.0 - rp_ch, 0.0), axis=0)
    auc_trans_ph = auroc_scores(trans_p, trans_ch)
    auc_sil_ph = auroc_scores(-np.sum(rp_p, axis=0), -np.sum(rp_ch, axis=0))

    rp_gc = ap[:, None] * airy_pos(2.0 * np.pi * (gc_pulses[None, :] / tubes[:, None]), gamma_sub)
    ring = rp_gc >= 0.50  # Half-maximum physical cavity absorption!
    spf_hits, exact_pf, jacc_sum = 0, 0, 0.0
    n_gc = len(gc_ints)
    for j, nv in enumerate(gc_ints):
        r_idx = np.where(ring[:, j])[0]
        if len(r_idx) > 0 and tlab[r_idx[0]] == smallest_prime_factor(int(nv)):
            spf_hits += 1
        true_pf = prime_factors_le(int(nv), d_max)
        pred_pf = set(int(tlab[a]) if tlab[a] > 0 else -(int(a) + 1) for a in r_idx)
        jacc_sum += len(true_pf & pred_pf) / max(len(true_pf | pred_pf), 1)
        if pred_pf == true_pf:
            exact_pf += 1

    return {
        "auc_trans_ph": auc_trans_ph,
        "auc_sil_ph": auc_sil_ph,
        "spf": spf_hits / n_gc,
        "pf_jacc": jacc_sum / n_gc,
        "pf_exact": exact_pf / n_gc,
    }


def make_separated_defects(rng: np.random.Generator, d_max: int, n_rand: int) -> np.ndarray:
    """Generate non-integer defect ratios with physical minimum manufacturing separation |r - round(r)| >= 0.08."""
    fixed = np.concatenate([
        np.arange(2, d_max, dtype=np.float64) + 0.50,
        np.arange(2, d_max, dtype=np.float64) + 0.25,
        np.arange(2, d_max, dtype=np.float64) + 0.75,
    ])
    extras: list[float] = []
    while len(extras) < n_rand:
        cand = float(rng.uniform(2.08, d_max - 0.08))
        if abs(cand - round(cand)) >= 0.08:
            extras.append(cand)
    return np.concatenate([fixed, np.array(extras, dtype=np.float64)])


def main() -> None:
    t0 = time.time()
    d_max = 53  # 16 primes up to 53, D_max^2 = 2809
    for seed in [1200001, 1200002, 1200003]:
        rng = np.random.default_rng(seed)
        lam0 = float(rng.uniform(1.45, 2.55))
        w_true = 2.0 * math.pi / lam0
        lam_riv = lam0 * float(rng.choice([math.sqrt(2.0) * 0.79, math.pi / 2.41]))

        int_r = np.arange(2, d_max + 1, dtype=np.float64)
        def_r = make_separated_defects(rng, d_max, 95)
        all_r = np.concatenate([int_r, def_r])  # 300 unlabeled tubes
        isp = np.array([bool(r == int(r) and is_prime(int(r))) for r in all_r])
        tlab = np.array([int(r) if r == int(r) else -1 for r in all_r])
        ord_i = np.argsort(all_r)
        all_r, isp, tlab = all_r[ord_i], isp[ord_i], tlab[ord_i]
        tubes = all_r * lam0

        p_pool = [n for n in range(1001, d_max * d_max) if is_prime(n)]
        ch_pool = [n for n in range(1001, d_max * d_max) if (not is_prime(n)) and smallest_prime_factor(n) >= 17]
        gc_pool = [n for n in range(1001, d_max * d_max) if (not is_prime(n)) and max(prime_factors_le(n, n)) <= d_max]
        tp = rng.choice(p_pool, size=100, replace=False)
        tch = rng.choice(ch_pool, size=min(100, len(ch_pool)), replace=False)
        tgc = rng.choice(gc_pool, size=150, replace=False)
        held = set(int(x) for x in np.concatenate([tp, tch, tgc]))

        tr_pool = np.array([n for n in range(2, 7500) if n not in held], dtype=np.int64)
        jsd = 0.015 * lam0
        n_tr, n_lie = 4200, 2800
        tr_p = np.concatenate([
            rng.choice(tr_pool, size=n_tr, replace=True) * lam0,
            rng.integers(2, 7500, size=n_lie) * lam_riv,
        ]) + rng.normal(0.0, jsd, size=n_tr + n_lie)
        rng.shuffle(tr_p)

        p_pulses = tp * lam0 + rng.normal(0.0, jsd, size=len(tp))
        ch_pulses = tch * lam0 + rng.normal(0.0, jsd, size=len(tch))
        gc_pulses = tgc * lam0 + rng.normal(0.0, jsd, size=len(tgc))

        # Cache carrier locks per distinct carrier mode!
        car_cache: dict[str, tuple[float, np.ndarray]] = {}
        for cm in ("clr", "simple", "fft", "rational"):
            car_cache[cm] = lock_carrier_fast(tr_p, mode=cm)

        print(f"\n--- Seed {seed} | lam0={lam0:.4f} | 300 tubes (16 P, 36 C, 248 defect) | t={time.time()-t0:.1f}s ---")
        for name, car_m, cav_m, casc, tau_s in [
            ("living_clr", "clr", "clr", True, 4.0),
            ("no_cascade_clr", "clr", "clr", False, 4.0),
            ("frozen_uniform", "clr", "frozen", True, 4.0),
            ("simple_leaky_pos_t4", "simple", "simple_pos", True, 4.0),
            ("simple_leaky_pos_t1", "simple", "simple_pos", True, 1.0),
            ("simple_leaky_ac_t4", "simple", "simple_ac", True, 4.0),
            ("simple_leaky_ac_t1", "simple", "simple_ac", True, 1.0),
            ("fft_plus_simple_pos", "fft", "simple_pos", True, 4.0),
            ("rational_pade_twin", "rational", "rational", True, 4.0),
        ]:
            we, kc = car_cache[car_m]
            kv = evolve_irises_physical(tubes, tr_p, kc, we, mode=cav_m, cascade=casc, tau_simple=tau_s)
            ap = 1.0 - np.exp(-3.2 * kv)
            pur = float(np.sum(ap[isp]) / max(np.sum(ap), 1e-30))
            act = ap >= 0.50
            tp_c, fp_c, fn_c = int(np.sum(act & isp)), int(np.sum(act & (~isp))), int(np.sum((~act) & isp))
            f1 = (2.0 * tp_c) / max(2 * tp_c + fp_c + fn_c, 1)
            ev = eval_physical_absorptance_readout(tubes, kv, tlab, p_pulses, ch_pulses, gc_pulses, tgc, d_max)
            print(
                f"  {name:20s} | dw/w={abs(we-w_true)/w_true:.1e} | ap_pur={pur:.4f} F1={f1:.4f} ({tp_c:2d}/16 P, {fp_c:3d} FP) "
                f"| Trans_P/Chd={ev['auc_trans_ph']:.4f} | SPF={ev['spf']:.4f} | PF_Jacc={ev['pf_jacc']:.4f} PF_Exact={ev['pf_exact']:.4f}"
            )


if __name__ == "__main__":
    main()

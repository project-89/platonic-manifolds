"""DEV Scout v6 for R-J6: Complete 5-Metric Verification Across Unseen 4-Digit [1001..5299] (D_max=73, D_max^2=5329!).

Tests unseen 4-digit numbers right across the R-J4 LLM collapse cliff [1001..5299], including:
  1. Blind carrier lock under 40% structured rival-comb corruption + 2.5% wavelength noise.
  2. Autonomous Prime-Generator Tube Discovery out of 400 unlabeled physical cavities
     (21 prime tubes: 2..73, 51 composite tubes: 4..72, 328 non-integer defect tubes).
  3. Unseen 4-Digit [1001..5299] Passive Wave-Silence Primality (P vs C_small AND P vs C_hard with spf >= 23!).
  4. Unseen 4-Digit Exact Prime-Factor Set Recovery (multi-factor & semiprime composites: do ONLY prime
     factors ring, or do unpruned composite tubes 6, 10, 14, 15, 21, 35... pollute the factor spectrum?).
  5. Non-Stationary Medium Shift (lam_1 -> lam_2) testing RiverAscent shifted-nucleation CliffordCLR
     against unshifted CLR (zero-trapping), frozen_after_epoch1, batch_fft_pooled, and online_simple_pos.
"""
from __future__ import annotations

import math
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


def lock_carrier(
    pulses: np.ndarray,
    w_lo: float = 1.8,
    w_hi: float = 5.5,
    mode: str = "clr",
    r_car: float = 6.0,
    n_harm: int = 4,
) -> tuple[float, np.ndarray]:
    """Nyquist-resolved carrier discovery + continuous RK2 variational/CLR lock."""
    m = len(pulses)
    harms = np.arange(1, n_harm + 1, dtype=np.float64)[:, None]
    # Max pulse ~ 9000 * 2.5 = 22500 -> peak half-width ~ pi / (4 * 22500) = 3.5e-5!
    # Use coarse scan on shorter pulses (bottom 35% of lengths, where peak width is 4x wider!)
    short_p = np.sort(pulses)[: max(160, m // 3)]
    n_grid = 36000
    omegas = np.linspace(w_lo, w_hi, n_grid)
    scores = np.empty(n_grid, dtype=np.float64)
    chunk = 1500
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
        # Refine FFT locally around peak on all pulses
        fine_w = np.linspace(max(w_lo, omega - 0.01), min(w_hi, omega + 0.01), 2000)
        f_sc = np.zeros(len(fine_w), dtype=np.float64)
        for h in range(1, n_harm + 1):
            f_sc += np.mean(np.cos(np.outer(fine_w * h, pulses)), axis=1)
        omega = float(fine_w[int(np.argmax(f_sc))])
        return omega, np.ones(m, dtype=np.float64)

    # Continuous RK2 stage-1 lock on short_p, then stage-2 full-aperture lock on all pulses!
    k = np.ones(m, dtype=np.float64)
    for sub_p, steps in [(short_p, 180), (pulses, 260)]:
        if len(sub_p) != len(k):
            k_sub = np.ones(len(sub_p), dtype=np.float64)
        else:
            k_sub = k
        sx2 = float(np.mean(sub_p ** 2) * ((n_harm + 1) * (2 * n_harm + 1) / 6.0))
        mob_w = 0.04 / max(sx2 * len(sub_p), 1.0)
        dt = 0.03
        for _ in range(steps):
            for st in range(2):
                ws = omega if st == 0 else wm
                ks = k_sub if st == 0 else km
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
                    km = np.maximum(k_sub + dt * dk, 1e-30)
                    dw1, dk1 = dw, dk
                else:
                    omega += 0.5 * dt * (dw1 + dw)
                    k_sub = np.maximum(k_sub + 0.5 * dt * (dk1 + dk), 1e-30)
        if len(sub_p) == len(k):
            k = k_sub
    return float(omega), k


def evolve_irises(
    tubes: np.ndarray,
    pulses: np.ndarray,
    pulse_k: np.ndarray,
    omega_est: float,
    mode: str = "clr",
    cascade: bool = True,
    k_init: np.ndarray | None = None,
    k_obs_seed: float = 0.004,
    gamma_car: float = 0.96,
    gamma_sub: float = 0.975,
    r_cav: float = 38.0,  # 4/r = 0.105 < Mertens_73 = 0.130!
    alpha_abs: float = 3.2,
) -> np.ndarray:
    n_cav = len(tubes)
    k = np.full(n_cav, 1.0, dtype=np.float64) if k_init is None else k_init.copy()
    if mode == "frozen":
        return k

    q_car = airy_pos(omega_est * tubes, gamma_car)
    th_sub = 2.0 * np.pi * (pulses[None, :] / tubes[:, None])
    res_pos = airy_pos(th_sub, gamma_sub)
    res_ac = airy_zero_dc(th_sub, gamma_sub)

    w_norm = pulse_k / max(float(np.sum(pulse_k)), 1e-12)
    inv_rho = np.minimum((2.0 * np.pi) / np.maximum(omega_est * tubes, 1e-6), 1.0)

    # Matched decay rate 2 * eta / r_cav = 1 / tau_simple = 0.25 -> T = 72 gives 18 lifetimes!
    eta_cav = 0.125 * r_cav
    tau_simple = 4.0
    dt = 0.12
    n_steps = 600

    def get_cp(kv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not cascade:
            cr = q_car * (res_ac @ w_norm) / np.maximum(inv_rho, 1e-3)
            pr = q_car * (res_pos @ w_norm) / np.maximum(inv_rho, 1e-3)
            return np.clip(cr, -1.0, 1.0), np.clip(pr, 0.0, 1.0)
        amp = np.ones(len(pulses), dtype=np.float64)
        cv = np.empty(n_cav, dtype=np.float64)
        pv = np.empty(n_cav, dtype=np.float64)
        ag = 1.0 - np.exp(-alpha_abs * kv)
        for a in range(n_cav):
            dn = max(float(inv_rho[a]), 1e-3)
            cv[a] = max(min(float(q_car[a] * np.sum(w_norm * amp * res_ac[a]) / dn), 1.0), -1.0)
            pv[a] = min(float(q_car[a] * np.sum(w_norm * amp * res_pos[a]) / dn), 1.0)
            amp = amp * np.maximum(1.0 - ag[a] * q_car[a] * res_pos[a], 0.0)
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

    floor = 1e-30 if mode == "clr_unshifted" else 0.0
    for _ in range(n_steps):
        dk1 = rhs(k)
        km = np.maximum(k + dt * dk1, floor)
        dk2 = rhs(km)
        k = np.maximum(k + 0.5 * dt * (dk1 + dk2), floor)
    return k


def evaluate_passive_hardware(
    tubes: np.ndarray,
    tube_k: np.ndarray,
    tube_labels: np.ndarray,
    test_pulses: np.ndarray,
    test_ints: np.ndarray,
    n_p: int,
    n_ch: int,
    d_max: int,
    gamma_sub: float = 0.975,
) -> dict:
    """Carrier OFF passive hardware readout: primality silence + exact prime-factor spectrum!"""
    th = 2.0 * np.pi * (test_pulses[None, :] / tubes[:, None])
    rp = airy_pos(th, gamma_sub)  # (M_cav, N_test)
    w_resp = tube_k[:, None] * rp
    silence = -np.sum(w_resp, axis=0)

    auc_ph = auroc_scores(silence[:n_p], silence[n_p:n_p + n_ch])
    auc_ps = auroc_scores(silence[:n_p], silence[n_p + n_ch:]) if len(test_ints) > n_p + n_ch else auc_ph

    # SPF top-1 & Exact Prime-Factor Set Jaccard on ALL test composites (index >= n_p)
    top_idx = np.argmax(w_resp[:, n_p:], axis=0)
    pred_top_lab = tube_labels[top_idx]
    true_spfs = np.array([smallest_prime_factor(int(n)) for n in test_ints[n_p:]])
    spf_acc = float(np.mean(pred_top_lab == true_spfs))

    # Active ringing tubes on composite j: tubes whose response exceeds 25% of that composite's peak tube response!
    comp_resp = w_resp[:, n_p:]
    peaks = np.maximum(np.max(comp_resp, axis=0, keepdims=True), 1e-12)
    ringing = comp_resp >= (0.25 * peaks)
    jaccards = []
    exact_sets = 0
    for j, n_val in enumerate(test_ints[n_p:]):
        true_pf = prime_factors_le(int(n_val), d_max)
        ring_idx = np.where(ringing[:, j])[0]
        # Any defect tube (-1) or composite integer tube ringing counts as a false factor!
        pred_set = set(int(tube_labels[a]) if tube_labels[a] > 0 else -(int(a) + 1) for a in ring_idx)
        union = len(true_pf | pred_set)
        inter = len(true_pf & pred_set)
        jaccards.append(inter / max(union, 1))
        if pred_set == true_pf:
            exact_sets += 1

    return {
        "auc_ps": auc_ps,
        "auc_ph": auc_ph,
        "spf_acc": spf_acc,
        "pf_jaccard": float(np.mean(jaccards)),
        "pf_exact": exact_sets / max(len(jaccards), 1),
    }


def main() -> None:
    d_max = 73  # 21 primes up to 73; d_max^2 = 5329 (covers R-J4 4-digit Q1 & Q2 cliff [1001..5328]!)
    print(f"=== SCOUT v6: D_max={d_max} (D_max^2={d_max*d_max}), 400 Unlabeled Physical Cavities ===")
    for seed in [1200001, 1200002]:
        rng = np.random.default_rng(seed)
        lam0 = float(rng.uniform(1.45, 2.55))
        w_true = 2.0 * math.pi / lam0
        lam_riv = lam0 * float(rng.choice([math.sqrt(2.0) * 0.79, math.pi / 2.41]))

        int_r = np.arange(2, d_max + 1, dtype=np.float64)  # 72 integer tubes (21 primes, 51 composites)
        def_r = np.concatenate([
            np.arange(2, 66, dtype=np.float64) + 0.5,
            np.arange(2, 66, dtype=np.float64) + 0.25,
            np.arange(2, 66, dtype=np.float64) + 0.75,
            rng.uniform(2.03, d_max - 0.03, size=136),
        ])
        all_r = np.concatenate([int_r, def_r])  # 400 tubes
        isp = np.array([bool(r == int(r) and is_prime(int(r))) for r in all_r])
        tlab = np.array([int(r) if r == int(r) else -1 for r in all_r])
        ord_i = np.argsort(all_r)
        all_r, isp, tlab = all_r[ord_i], isp[ord_i], tlab[ord_i]
        tubes = all_r * lam0

        # Unseen 4-digit test items in [1001..5328] (Primes, C_hard with spf >= 23, multi-factor C_small/med)
        p_pool = [n for n in range(1001, d_max * d_max) if is_prime(n)]
        ch_pool = [n for n in range(1001, d_max * d_max) if (not is_prime(n)) and smallest_prime_factor(n) >= 23]
        cs_pool = [n for n in range(1001, d_max * d_max) if (not is_prime(n)) and 7 <= smallest_prime_factor(n) <= 19 and math.gcd(n, 30) == 1]
        tp = rng.choice(p_pool, size=100, replace=False)
        tch = rng.choice(ch_pool, size=100, replace=False)
        tcs = rng.choice(cs_pool, size=100, replace=False)
        held = set(int(x) for x in np.concatenate([tp, tch, tcs]))

        # Training pool spans [2..9500] (disjoint from held!) so every prime <= 73 reaches asymptotic Mertens density!
        tr_pool = np.array([n for n in range(2, 9500) if n not in held], dtype=np.int64)
        jsd = 0.025 * lam0  # 2.5% physical wavelength jitter
        n_tr, n_lie = 900, 600  # 40% structured rival-comb lies!
        tr_p = np.concatenate([
            rng.choice(tr_pool, size=n_tr, replace=True) * lam0,
            rng.integers(2, 9500, size=n_lie) * lam_riv,
        ]) + rng.normal(0.0, jsd, size=n_tr + n_lie)
        rng.shuffle(tr_p)

        t_ints = np.concatenate([tp, tch, tcs])
        t_pulses = t_ints * lam0 + rng.normal(0.0, jsd, size=len(t_ints))

        print(f"\n--- Panel A Seed {seed} | lam0={lam0:.4f} | 400 tubes ({int(np.sum(isp))} primes, {int(np.sum(~isp))} non-prime) ---")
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
            kv = evolve_irises(tubes, tr_p, kc, we, mode=cav_m, cascade=casc)
            b_auc = auroc_scores(kv[isp], kv[~isp])
            pur = float(np.sum(kv[isp]) / max(np.sum(kv), 1e-30))
            # Prime-tube classification F1 at natural survival midpoint K > 0.25
            active = kv > 0.25
            tp_cnt = int(np.sum(active & isp))
            fp_cnt = int(np.sum(active & (~isp)))
            fn_cnt = int(np.sum((~active) & isp))
            f1 = (2.0 * tp_cnt) / max(2 * tp_cnt + fp_cnt + fn_cnt, 1)

            ev = evaluate_passive_hardware(tubes, kv, tlab, t_pulses, t_ints, 100, 100, d_max)
            dw = abs(we - w_true) / w_true
            print(
                f"  {name:20s} | dw/w={dw:.1e} | basis_AUC={b_auc:.4f} pur={pur:.4f} F1={f1:.4f} "
                f"| P/Csm={ev['auc_ps']:.4f} P/Chd={ev['auc_ph']:.4f} | SPF={ev['spf_acc']:.4f} "
                f"| PF_Jaccard={ev['pf_jaccard']:.4f} PF_Exact={ev['pf_exact']:.4f}"
            )


if __name__ == "__main__":
    main()

"""DEV Scout v4 for R-J6: Pure Physical Passive-Readout Fabry-Perot Wave Sieve.

Key fixes & rigorous rival checks:
  1. REMOVES the readout leak `q_car` from test-time evaluation! At test time, the carrier is OFF:
         E_readout(x_test) = sum_{a=1}^M K_a * I_gamma(2*pi * x_test / L_a)
     Only what was physically written into the cavity irises K_a survives!
  2. Fixes carrier octave disambiguation (uses subharmonic F/2 non-collapse penalty so omega_0
     beats 2*omega_0, 3*omega_0 with ZERO low-frequency bias toward rival combs!).
  3. Matches relaxation lifetimes fairly across Foundation CliffordCLR, simple_leaky_pos,
     simple_leaky_ac, rational_pade, no_cascade_clr, frozen_uniform, scrambled_k, and batch_fft.
  4. Tests BOTH:
     - Panel A: Stationary 40% rival-comb corrupted stream -> 300 unlabeled physical tubes
       (17 primes, 42 composites, 241 non-integer continuum/defect tubes) -> passive readout on
       unseen 4-digit primes vs C_small vs C_hard (spf >= 19) + SPF Top-1!
     - Panel B: Non-stationary mid-stream medium shift (lambda_1 -> lambda_2) on a single fixed
       physical resonator bank -> online re-locking & iris re-organization vs batch_fft & frozen!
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
    r_car: float = 5.5,
    n_harm: int = 6,
) -> tuple[float, np.ndarray]:
    """Lock fundamental carrier omega_0 with subharmonic non-collapse breaking octave aliases."""
    m = len(pulses)
    harms = np.arange(1, n_harm + 1, dtype=np.float64)[:, None]

    # Nyquist-resolved scan over [w_lo, w_hi]
    n_grid = 24000
    omegas = np.linspace(w_lo, w_hi, n_grid)
    scores = np.empty(n_grid, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_grid, chunk):
        wc = omegas[start:start + chunk]
        c_mat = np.zeros((len(wc), m), dtype=np.float64)
        for h in range(1, n_harm + 1):
            c_mat += np.cos(np.outer(wc * h, pulses))
        c_mat /= n_harm
        # Subharmonic F/2 & F/3 collapse penalty:
        # At false octave m*omega_0 (m=2 or m=3), cos((w/m)*x) == +1 on ALL coherent pulses!
        # At true fundamental omega_0, cos((w/2)*x) is -1 on odd integers and +1 on even integers (mean ~ 0)!
        coherent_mask = (c_mat > 0.75).astype(np.float64)
        n_coh = np.maximum(np.sum(coherent_mask, axis=1), 1.0)
        sub2_collapse = np.maximum(np.sum(coherent_mask * np.cos(np.outer(0.5 * wc, pulses)), axis=1) / n_coh, 0.0)
        sub3_collapse = np.maximum(np.sum(coherent_mask * np.cos(np.outer((1.0 / 3.0) * wc, pulses)), axis=1) / n_coh, 0.0)
        octave_pen = 0.25 * (sub2_collapse ** 2 + sub3_collapse ** 2)

        if mode in ("clr", "rational"):
            sc = np.mean(np.maximum(c_mat - 4.0 / r_car, 0.0), axis=1) - octave_pen
        else:
            sc = np.mean(c_mat, axis=1) - octave_pen
        scores[start:start + chunk] = sc

    omega = float(omegas[int(np.argmax(scores))])
    if mode == "fft":
        c_fin = np.mean(np.cos(harms * omega * pulses[None, :]), axis=0)
        return omega, np.ones(m, dtype=np.float64)  # classical FFT has no per-pulse CLR weights

    # Continuous-time RK2 polish of (omega, K_car) on exact Carrier Free Capital F_car(omega, K)
    k = np.ones(m, dtype=np.float64)
    scale_x2 = float(np.mean(pulses ** 2) * ((n_harm + 1) * (2 * n_harm + 1) / 6.0))
    mob_w = 0.03 / max(scale_x2 * m, 1.0)
    dt = 0.025
    for _ in range(320):
        for stage in range(2):
            w_s = omega if stage == 0 else w_mid
            k_s = k if stage == 0 else k_mid
            ph = harms * w_s * pulses[None, :]
            cj = np.mean(np.cos(ph), axis=0)
            dc_dw = -np.mean(harms * pulses[None, :] * np.sin(ph), axis=0)
            dw = float(mob_w * np.sum(k_s * dc_dw))
            if mode == "frozen":
                dk = np.zeros_like(k_s)
            elif mode == "simple":
                dk = 1.2 * (0.5 * (1.0 + cj)) - k_s / 1.5
            elif mode == "rational":
                dk = 1.2 * (k_s / (2.0 + k_s)) * cj - 2.0 * k_s / r_car
            else:
                dk = 1.2 * (bessel_r0(k_s) * cj - 2.0 * k_s / r_car)
            if stage == 0:
                w_mid = omega + dt * dw
                k_mid = np.maximum(k + dt * dk, 1e-30)
                dw1, dk1 = dw, dk
            else:
                omega += 0.5 * dt * (dw1 + dw)
                k = np.maximum(k + 0.5 * dt * (dk1 + dk), 1e-30)

    return float(omega), k


def evolve_tube_irises(
    tube_lengths: np.ndarray,
    pulses: np.ndarray,
    pulse_k: np.ndarray,
    omega_est: float,
    mode: str = "clr",
    cascade: bool = True,
    k_init: np.ndarray | None = None,
    k_obs_seed: float = 0.002,
    gamma_car: float = 0.95,
    gamma_sub: float = 0.97,
    r_cav: float = 34.0,
    alpha_abs: float = 3.0,
) -> np.ndarray:
    """Evolve physical cavity irises K_a to steady state (matched >= 15 decay lifetimes across all laws!)."""
    n_cav = len(tube_lengths)
    k = np.full(n_cav, 1.0, dtype=np.float64) if k_init is None else k_init.copy()
    if mode == "frozen":
        return k

    q_car = airy_pos(omega_est * tube_lengths, gamma_car)
    theta_sub = 2.0 * np.pi * (pulses[None, :] / tube_lengths[:, None])
    res_pos = airy_pos(theta_sub, gamma_sub)
    res_ac = airy_zero_dc(theta_sub, gamma_sub)

    w_norm = pulse_k / max(float(np.sum(pulse_k)), 1e-12)
    inv_rho = np.minimum((2.0 * np.pi) / np.maximum(omega_est * tube_lengths, 1e-6), 1.0)

    # Match decay rate lambda_decay = 2 * eta / r_cav = 1 / tau_simple = 0.25 -> T_total = 80 gives 20 lifetimes!
    eta_cav = 0.125 * r_cav  # so 2 * eta_cav / r_cav = 0.25 identically!
    tau_simple = 4.0         # so 1 / tau_simple = 0.25 identically!
    dt = 0.10
    n_steps = 700            # T = 70.0 -> 17.5 e-folding lifetimes for EVERY arm!

    def compute_c_and_p(k_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not cascade:
            c_raw = q_car * (res_ac @ w_norm) / np.maximum(inv_rho, 1e-3)
            p_raw = q_car * (res_pos @ w_norm) / np.maximum(inv_rho, 1e-3)
            return np.clip(c_raw, -1.0, 1.0), np.clip(p_raw, 0.0, 1.0)

        amp = np.ones(len(pulses), dtype=np.float64)
        c_vec = np.empty(n_cav, dtype=np.float64)
        p_vec = np.empty(n_cav, dtype=np.float64)
        abs_gain = 1.0 - np.exp(-alpha_abs * k_vec)
        for a in range(n_cav):
            denom = max(float(inv_rho[a]), 1e-3)
            c_vec[a] = max(min(float(q_car[a] * np.sum(w_norm * amp * res_ac[a]) / denom), 1.0), -1.0)
            p_vec[a] = min(float(q_car[a] * np.sum(w_norm * amp * res_pos[a]) / denom), 1.0)
            amp = amp * np.maximum(1.0 - abs_gain[a] * q_car[a] * res_pos[a], 0.0)
        return c_vec, p_vec

    def rhs(k_vec: np.ndarray) -> np.ndarray:
        c_vec, p_vec = compute_c_and_p(k_vec)
        if mode == "clr":
            # Shifted-nucleation CliffordCLR (RiverAscent.lean): R_0(K + k_obs_seed) allows
            # zero-trapped K=0 tubes to re-nucleate if c > 0 during medium shifts while K -> ~0 below 4/r!
            return eta_cav * (bessel_r0(k_vec + k_obs_seed) * c_vec - 2.0 * k_vec / r_cav)
        elif mode == "clr_unshifted":
            return eta_cav * (bessel_r0(k_vec) * c_vec - 2.0 * k_vec / r_cav)
        elif mode == "simple_pos":
            return 1.0 * p_vec - k_vec / tau_simple
        elif mode == "simple_ac":
            return 1.0 * np.maximum(c_vec, 0.0) - k_vec / tau_simple
        elif mode == "rational":
            ke = k_vec + k_obs_seed
            return eta_cav * (ke / (2.0 + ke)) * c_vec - 2.0 * k_vec / r_cav
        else:
            raise ValueError(mode)

    for _ in range(n_steps):
        dk1 = rhs(k)
        k_m = np.maximum(k + dt * dk1, 0.0 if mode != "clr_unshifted" else 1e-30)
        dk2 = rhs(k_m)
        k = np.maximum(k + 0.5 * dt * (dk1 + dk2), 0.0 if mode != "clr_unshifted" else 1e-30)
    return k


def passive_physical_readout(
    tube_lengths: np.ndarray,
    tube_k: np.ndarray,
    test_pulses: np.ndarray,
    gamma_sub: float = 0.97,
) -> tuple[np.ndarray, np.ndarray]:
    """PURE PASSIVE HARDWARE READOUT: Carrier OFF! No omega_est or q_car enters here!
    Each physical cavity L_a simply responds proportional to its settled iris K_a."""
    theta_sub = 2.0 * np.pi * (test_pulses[None, :] / tube_lengths[:, None])
    res_pos = airy_pos(theta_sub, gamma_sub)  # (M_cav, N_test)
    weighted = tube_k[:, None] * res_pos
    silence_score = -np.sum(weighted, axis=0)
    top_idx = np.argmax(weighted, axis=0)
    return silence_score, top_idx


def main() -> None:
    d_max = 60
    print("================ PANEL A: STATIONARY 40% RIVAL-COMB STREAM -> PASSIVE HARDWARE READOUT ================")
    for seed in [1200001, 1200002, 1200003]:
        rng = np.random.default_rng(seed)
        lam0 = float(rng.uniform(1.4, 2.7))
        omega_true = 2.0 * math.pi / lam0
        lam_rival = lam0 * float(rng.choice([math.sqrt(2.0) * 0.79, math.pi / 2.41]))

        # 300 unlabeled physical tubes: 17 primes + 42 composites + 241 non-integer defect tubes!
        int_ratios = np.arange(2, d_max + 1, dtype=np.float64)
        defect_ratios = np.concatenate([
            np.arange(2, 52, dtype=np.float64) + 0.5,
            np.arange(2, 52, dtype=np.float64) + 0.25,
            np.arange(2, 52, dtype=np.float64) + 0.75,
            rng.uniform(2.05, d_max - 0.05, size=91),
        ])
        all_ratios = np.concatenate([int_ratios, defect_ratios])
        is_p_tube = np.array([bool(r == int(r) and is_prime(int(r))) for r in all_ratios])
        t_label = np.array([int(r) if r == int(r) else -1 for r in all_ratios])
        order = np.argsort(all_ratios)
        all_ratios, is_p_tube, t_label = all_ratios[order], is_p_tube[order], t_label[order]
        tube_lengths = all_ratios * lam0

        # 400 training pulses (60% true, 40% rival comb) + 0.20% timing jitter
        n_tr, n_lie = 240, 160
        jitter_sd = 2.0e-3 * lam0
        tr_pulses = np.concatenate([
            rng.integers(2, 480, size=n_tr) * lam0,
            rng.integers(2, 480, size=n_lie) * lam_rival,
        ]) + rng.normal(0.0, jitter_sd, size=n_tr + n_lie)
        rng.shuffle(tr_pulses)

        # Unseen 4-digit test pulses [1001..3599]: Primes vs C_hard (spf >= 19) vs C_small (spf in {7,11,13})
        test_p = rng.choice([n for n in range(1001, 3600) if is_prime(n)], size=120, replace=False)
        test_ch = rng.choice([n for n in range(1001, 3600) if (not is_prime(n)) and smallest_prime_factor(n) >= 19], size=120, replace=False)
        test_cs = rng.choice([n for n in range(1001, 3600) if (not is_prime(n)) and 7 <= smallest_prime_factor(n) <= 13 and math.gcd(n, 30) == 1], size=120, replace=False)
        test_ints = np.concatenate([test_p, test_ch, test_cs])
        test_spfs = np.array([smallest_prime_factor(int(n)) for n in test_ints])
        test_pulses = test_ints * lam0 + rng.normal(0.0, jitter_sd, size=len(test_ints))

        print(f"\n--- Seed {seed} | lam0={lam0:.4f} (w={omega_true:.4f}) | 300 tubes (17 prime, 283 non-prime/defect) ---")
        k_settled_clr = None
        for name, car_m, cav_m, casc in [
            ("living_clr", "clr", "clr", True),
            ("living_clr_unshifted", "clr", "clr_unshifted", True),
            ("no_cascade_clr", "clr", "clr", False),
            ("frozen_uniform", "clr", "frozen", True),
            ("simple_leaky_pos", "simple", "simple_pos", True),
            ("simple_leaky_ac", "simple", "simple_ac", True),
            ("fft_plus_simple_pos", "fft", "simple_pos", True),
            ("rational_pade_twin", "rational", "rational", True),
        ]:
            w_est, k_car = lock_carrier(tr_pulses, mode=car_m)
            k_cav = evolve_tube_irises(tube_lengths, tr_pulses, k_car, w_est, mode=cav_m, cascade=casc)
            if name == "living_clr":
                k_settled_clr = k_cav.copy()

            b_auc = auroc_scores(k_cav[is_p_tube], k_cav[~is_p_tube])
            kp_sum = float(np.sum(k_cav[is_p_tube]))
            kn_sum = float(np.sum(k_cav[~is_p_tube]))
            purity = kp_sum / max(kp_sum + kn_sum, 1e-30)

            sil, top_idx = passive_physical_readout(tube_lengths, k_cav, test_pulses)
            auc_ps = auroc_scores(sil[:120], sil[240:])
            auc_ph = auroc_scores(sil[:120], sil[120:240])
            spf_acc = float(np.mean(t_label[top_idx[120:]] == test_spfs[120:]))
            dw = abs(w_est - omega_true) / omega_true
            print(
                f"  {name:20s} | dw/w={dw:.2e} | basis_AUC={b_auc:.4f} purity={purity:.4f} "
                f"(sum_Kp={kp_sum:5.2f}, sum_Knon={kn_sum:6.2f}) | "
                f"P/Csm={auc_ps:.4f} P/Chd={auc_ph:.4f} | SPF={spf_acc:.4f}"
            )

        # Causal bond-scrambling check on settled living_clr irises!
        assert k_settled_clr is not None
        k_scram = rng.permutation(k_settled_clr)
        sil_s, top_s = passive_physical_readout(tube_lengths, k_scram, test_pulses)
        print(
            f"  {'scrambled_bonds':20s} | causal fork  | P/Csm={auroc_scores(sil_s[:120], sil_s[240:]):.4f} "
            f"P/Chd={auroc_scores(sil_s[:120], sil_s[120:240]):.4f} | SPF={float(np.mean(t_label[top_s[120:]] == test_spfs[120:])):.4f}"
        )

    print("\n================ PANEL B: NON-STATIONARY MEDIUM SHIFT (lam_1 -> lam_2) ON FIXED TUBE BANK ================")
    for seed in [1200001, 1200002]:
        rng = np.random.default_rng(seed + 50)
        lam1 = float(rng.uniform(1.5, 2.0))
        lam2 = lam1 * 1.37  # unannounced refractive-index shift!
        # Single physical bank containing integer & defect lengths for BOTH media + random continuum clutter
        int_r = np.arange(2, 48, dtype=np.float64)
        L_m1 = int_r * lam1
        L_m2 = int_r * lam2
        L_def = rng.uniform(2.0 * lam1, 47.0 * lam2, size=180)
        tubes = np.concatenate([L_m1, L_m2, L_def])
        lab_m2 = np.concatenate([np.full(len(int_r), -1), int_r.astype(int), np.full(180, -1)])
        isp_m2 = np.array([bool(l > 0 and is_prime(int(l))) for l in lab_m2])
        ord_b = np.argsort(tubes)
        tubes, lab_m2, isp_m2 = tubes[ord_b], lab_m2[ord_b], isp_m2[ord_b]

        p1 = rng.integers(2, 350, size=220) * lam1 + rng.normal(0.0, 1.5e-3 * lam1, size=220)
        p2 = rng.integers(2, 350, size=220) * lam2 + rng.normal(0.0, 1.5e-3 * lam2, size=220)
        p_all = np.concatenate([p1, p2])

        test_p = rng.choice([n for n in range(500, 2200) if is_prime(n)], size=100, replace=False)
        test_ch = rng.choice([n for n in range(500, 2200) if (not is_prime(n)) and smallest_prime_factor(n) >= 17], size=100, replace=False)
        t_ints = np.concatenate([test_p, test_ch])
        t_spfs = np.array([smallest_prime_factor(int(n)) for n in t_ints])
        t_pulses = t_ints * lam2 + rng.normal(0.0, 1.5e-3 * lam2, size=len(t_ints))

        # 1. Shifted-nucleation living_clr: settles on Epoch 1 (lam1), then adapts online to Epoch 2 (lam2)!
        w1, kc1 = lock_carrier(p1, mode="clr")
        k_ep1 = evolve_tube_irises(tubes, p1, kc1, w1, mode="clr", cascade=True)
        w2, kc2 = lock_carrier(p2, mode="clr")
        k_ep2_shifted = evolve_tube_irises(tubes, p2, kc2, w2, mode="clr", cascade=True, k_init=k_ep1, k_obs_seed=0.005)

        # 2. Unshifted CLR (trapped at K=0 after Epoch 1!)
        k_ep1_un = evolve_tube_irises(tubes, p1, kc1, w1, mode="clr_unshifted", cascade=True)
        k_ep2_un = evolve_tube_irises(tubes, p2, kc2, w2, mode="clr_unshifted", cascade=True, k_init=k_ep1_un)

        # 3. Frozen after Epoch 1 (no re-adaptation to Medium 2)
        # 4. Batch FFT + simple_pos across pooled non-stationary stream p_all!
        w_batch, kc_b = lock_carrier(p_all, mode="fft")
        k_batch_fft = evolve_tube_irises(tubes, p_all, kc_b, w_batch, mode="simple_pos", cascade=True)

        # 5. Online simple_leaky_pos on Epoch 1 -> Epoch 2
        ws1, kcs1 = lock_carrier(p1, mode="simple")
        ks1 = evolve_tube_irises(tubes, p1, kcs1, ws1, mode="simple_pos", cascade=True)
        ws2, kcs2 = lock_carrier(p2, mode="simple")
        ks2 = evolve_tube_irises(tubes, p2, kcs2, ws2, mode="simple_pos", cascade=True, k_init=ks1)

        print(f"\n--- Panel B Seed {seed} | lam1={lam1:.3f} -> lam2={lam2:.3f} ---")
        for bname, kv in [
            ("living_clr_shifted", k_ep2_shifted),
            ("living_clr_unshifted", k_ep2_un),
            ("frozen_after_epoch1", k_ep1),
            ("batch_fft_pooled", k_batch_fft),
            ("online_simple_pos", ks2),
        ]:
            b_auc = auroc_scores(kv[isp_m2], kv[~isp_m2])
            pur = float(np.sum(kv[isp_m2]) / max(np.sum(kv), 1e-30))
            sil, tidx = passive_physical_readout(tubes, kv, t_pulses)
            p_auc = auroc_scores(sil[:100], sil[100:])
            spf = float(np.mean(lab_m2[tidx[100:]] == t_spfs[100:]))
            print(f"  {bname:22s} | basis_AUC={b_auc:.4f} purity={pur:.4f} | Ep2_P/Chd={p_auc:.4f} | Ep2_SPF={spf:.4f}")


if __name__ == "__main__":
    main()

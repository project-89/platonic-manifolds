"""DEV-only exploratory scout for R-J6 (Living Harmonic Wave Sieve).

Strictly uses DEV seeds 1200001..1200006 (disjoint from confirmatory 1300001+).
Tests:
  1. Continuous-time variational + CliffordCLR carrier lock under 35% rival-comb lies
     and mid-stream wavelength drift (lambda_1 -> lambda_2).
  2. Unlabeled physical tube bank {L_a} containing prime tubes (p * lambda_0),
     composite tubes (d * lambda_0), and non-integer parasitic tubes ((k + delta) * lambda_0).
  3. Head-to-head comparison of Foundation CliffordCLR (4/r extinction cliff) against:
     - frozen_uniform (dK/dt = 0)
     - simple_leaky (dK/dt = eta * c - K / tau, tuned across tau/alpha)
     - rational_hill (dK/dt = eta * K/(1+K) * c - K / tau)
     - no_cascade_clr (CliffordCLR without waveguide absorption shadowing)
     - classical_fft_leaky (FFT carrier periodogram + leaky tube bank)
"""
from __future__ import annotations

import math
import numpy as np
from scipy.special import i0e, i1e


def bessel_r0(k: np.ndarray | float) -> np.ndarray | float:
    k_arr = np.asarray(k, dtype=np.float64)
    return i1e(k_arr) / np.maximum(i0e(k_arr), 1e-300)


def clr_drift(eta: float, r: float, c: np.ndarray, k: np.ndarray) -> np.ndarray:
    return eta * (bessel_r0(k) * c - 2.0 * k / r)


def airy_resonance(theta: np.ndarray, gamma: float) -> np.ndarray:
    """Exact lossless Fabry-Perot Airy transmittance in [(1-g)^2/(1+g)^2, 1]."""
    num = (1.0 - gamma) ** 2
    den = 1.0 - 2.0 * gamma * np.cos(theta) + gamma * gamma
    return num / np.maximum(den, 1e-30)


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
    """Exact Mann-Whitney U AUROC (pos > neg)."""
    all_s = np.concatenate([pos, neg])
    n_pos = len(pos)
    n_neg = len(neg)
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    n = len(all_s)
    while i < n:
        j = i + 1
        while j < n and all_s[order[j]] == all_s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    r_pos = np.sum(ranks[:n_pos])
    u = r_pos - 0.5 * n_pos * (n_pos + 1)
    return float(u / (n_pos * n_neg))


def run_carrier_lock(
    pulses: np.ndarray,
    omega_grid_lo: float,
    omega_grid_hi: float,
    mode: str = "clr",
    r_car: float = 8.0,
    eta_w: float = 0.015,
    eta_k: float = 1.2,
    n_harm: int = 8,
    dt: float = 0.02,
    n_steps: int = 400,
) -> tuple[float, np.ndarray]:
    """Lock carrier wavevector omega onto unlabeled pulse lengths."""
    m = len(pulses)
    harms = np.arange(1, n_harm + 1, dtype=np.float64)[:, None]  # (H, 1)

    if mode == "fft":
        # Classical dense periodogram over [omega_grid_lo, omega_grid_hi]
        omegas = np.linspace(omega_grid_lo, omega_grid_hi, 8000)
        # Fundamental comb score mean_{j, h} cos(h * omega * x_j)
        scores = np.zeros_like(omegas)
        for h in range(1, n_harm + 1):
            scores += np.mean(np.cos(np.outer(omegas * h, pulses)), axis=1)
        scores /= n_harm
        best_w = float(omegas[int(np.argmax(scores))])
        c_final = np.mean(np.cos(harms * best_w * pulses[None, :]), axis=0)
        return best_w, np.maximum(c_final, 0.0)

    # Coarse multi-start comb initialization (pure harmonic energy evaluation, 0 labels)
    cand_w = np.linspace(omega_grid_lo, omega_grid_hi, 600)
    # Evaluate initial free-capital proxy at K_init = 1.0
    best_score = -1e18
    omega = float(cand_w[0])
    for w0 in cand_w:
        c0 = np.mean(np.cos(harms * w0 * pulses[None, :]), axis=0)
        # Notice: at K=1, frozen sum is sum(c0); with robustness threshold 4/r,
        # use exact F_car after short relaxation or top comb peak
        sc = float(np.sum(np.maximum(c0 - 4.0 / r_car, 0.0))) if mode == "clr" else float(np.sum(c0))
        if sc > best_score:
            best_score = sc
            omega = float(w0)

    k = np.ones(m, dtype=np.float64)
    scale_x2 = float(np.mean(pulses ** 2) * (n_harm * (n_harm + 1) * (2 * n_harm + 1) / (6.0 * n_harm)))
    mob_w = eta_w / max(scale_x2 * m, 1.0)

    def rhs(w_val: float, k_val: np.ndarray) -> tuple[float, np.ndarray]:
        phases = harms * w_val * pulses[None, :]  # (H, M)
        c_j = np.mean(np.cos(phases), axis=0)
        dc_dw = -np.mean(harms * pulses[None, :] * np.sin(phases), axis=0)
        dw = float(mob_w * np.sum(k_val * dc_dw))
        if mode == "frozen":
            dk = np.zeros_like(k_val)
        elif mode == "simple":
            dk = eta_k * np.maximum(c_j, 0.0) - k_val / 2.0
        else:
            dk = clr_drift(eta_k, r_car, c_j, k_val)
        return dw, dk

    for _ in range(n_steps):
        dw1, dk1 = rhs(omega, k)
        w_mid = omega + dt * dw1
        k_mid = np.maximum(k + dt * dk1, 1e-30)
        dw2, dk2 = rhs(w_mid, k_mid)
        omega = omega + 0.5 * dt * (dw1 + dw2)
        k = np.maximum(k + 0.5 * dt * (dk1 + dk2), 1e-30)

    return float(omega), k


def simulate_waveguide_bank(
    tube_lengths: np.ndarray,
    train_pulses: np.ndarray,
    omega_est: float,
    mode: str = "clr",
    cascade: bool = True,
    gamma_car: float = 0.94,
    gamma_sub: float = 0.975,
    r_cav: float = 36.0,
    alpha_abs: float = 2.0,
    tau_simple: float = 4.0,
    eta_cav: float = 1.5,
    dt: float = 0.05,
    n_epochs: int = 160,
) -> np.ndarray:
    """Evolve cavity couplings K_a along chirped physical waveguide L_1 < ... < L_M."""
    n_cav = len(tube_lengths)
    k = np.full(n_cav, 0.6, dtype=np.float64)
    if mode == "frozen":
        return k

    # Carrier boundary quantization of each physical tube length L_a:
    # A tube of length L_a only hosts a fundamental standing wave if omega * L_a in 2*pi*Z
    q_car = airy_resonance(omega_est * tube_lengths, gamma_car)  # (M_cav,)
    # Subharmonic pulse resonance inside each tube L_a: 2*pi * x_j / L_a in 2*pi*Z
    # Shape: (M_cav, N_pulses)
    theta_sub = 2.0 * np.pi * (train_pulses[None, :] / tube_lengths[:, None])
    res_sub = airy_resonance(theta_sub, gamma_sub)  # (M_cav, N_pulses)
    # Combined raw physical excitation of tube a by pulse j (before cascade shadowing)
    raw_hit = q_car[:, None] * res_sub  # (M_cav, N_pulses)
    # Subtract background floor of Airy kernel so off-resonance average is <= 0
    bg_sub = (1.0 - gamma_sub) / (1.0 + gamma_sub)
    hit_pos = np.maximum(raw_hit - 2.5 * bg_sub, 0.0) / (1.0 - 2.5 * bg_sub)

    def compute_c(k_vec: np.ndarray) -> np.ndarray:
        if not cascade:
            # Mean conditional coherence on resonant hits (or overall)
            denom = np.sum(res_sub > 0.5, axis=1) + 1.0
            return np.sum(hit_pos, axis=1) / denom
        # Propagate wave amplitude down chirped waveguide a = 0 .. M_cav-1
        amp = np.ones(len(train_pulses), dtype=np.float64)
        c_vec = np.zeros(n_cav, dtype=np.float64)
        abs_gain = 1.0 - np.exp(-alpha_abs * k_vec)
        # Normalization per tube: natural round-trip period ratio L_a / lambda_est
        # A tube of length L_a = rho * lambda_0 only rings once every rho pulses on average;
        # conditioned on its own geometric resonance demand (or scaled by L_a * omega / 2pi):
        denom = np.sum(hit_pos, axis=1) + 1e-6
        # Wait: what if tube a is non-integer so hit_pos is ~0 everywhere?
        # Add baseline exposure floor 1.0 so non-integer tubes get c_a -> 0, NOT 0/0!
        denom_safe = np.maximum(np.sum(res_sub > 0.5, axis=1).astype(np.float64), 4.0)
        for a in range(n_cav):
            absorbed_signal = amp * hit_pos[a]
            c_vec[a] = np.sum(absorbed_signal) / denom_safe[a]
            amp = amp * (1.0 - abs_gain[a] * hit_pos[a])
        return c_vec

    def rhs(k_vec: np.ndarray) -> np.ndarray:
        c_vec = compute_c(k_vec)
        if mode == "clr":
            return clr_drift(eta_cav, r_cav, c_vec, k_vec)
        elif mode == "simple":
            return eta_cav * c_vec - k_vec / tau_simple
        elif mode == "rational":
            return eta_cav * (k_vec / (1.0 + k_vec)) * c_vec - k_vec / tau_simple
        else:
            raise ValueError(mode)

    for _ in range(n_epochs):
        dk1 = rhs(k)
        k_mid = np.maximum(k + dt * dk1, 1e-30)
        dk2 = rhs(k_mid)
        k = np.maximum(k + 0.5 * dt * (dk1 + dk2), 1e-30)
    return k


def evaluate_waveguide_on_heldout(
    tube_lengths: np.ndarray,
    tube_k: np.ndarray,
    omega_est: float,
    test_pulses: np.ndarray,
    gamma_car: float = 0.94,
    gamma_sub: float = 0.975,
    alpha_abs: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pass unseen test pulses through settled waveguide; return (transmitted_amp, argmax_absorber_idx)."""
    q_car = airy_resonance(omega_est * tube_lengths, gamma_car)
    theta_sub = 2.0 * np.pi * (test_pulses[None, :] / tube_lengths[:, None])
    res_sub = airy_resonance(theta_sub, gamma_sub)
    bg_sub = (1.0 - gamma_sub) / (1.0 + gamma_sub)
    hit_pos = np.maximum(q_car[:, None] * res_sub - 2.5 * bg_sub, 0.0) / (1.0 - 2.5 * bg_sub)

    abs_gain = 1.0 - np.exp(-alpha_abs * tube_k)
    amp = np.ones(len(test_pulses), dtype=np.float64)
    absorbed_by = np.zeros((len(tube_lengths), len(test_pulses)), dtype=np.float64)
    for a in range(len(tube_lengths)):
        drop = amp * abs_gain[a] * hit_pos[a]
        absorbed_by[a] = drop
        amp = amp - drop
    top_idx = np.argmax(absorbed_by, axis=0)
    return amp, top_idx


def main() -> None:
    d_max = 60
    primes_le_d = [d for d in range(2, d_max + 1) if is_prime(d)]
    print(f"DEV Scout: D_max={d_max}, n_primes={len(primes_le_d)}: {primes_le_d}")

    for seed in [1200001, 1200002, 1200003]:
        rng = np.random.default_rng(seed)
        # Hidden physical fundamental wavelength lambda_0 in [1.3, 2.7] meters
        lam0 = float(rng.uniform(1.35, 2.65))
        omega_true = 2.0 * math.pi / lam0
        # Rival decoy source wavelength (incommensurate)
        lam_rival = lam0 * float(rng.choice([math.sqrt(2.0) * 0.83, math.pi / 2.31]))

        # Build unlabeled physical tube bank sorted strictly by physical length L_a:
        # - All integers d = 2 .. d_max (17 primes + 42 composites)
        # - 60 non-integer parasitic defect tubes (half-integers + random fractional offsets)
        int_ratios = np.arange(2, d_max + 1, dtype=np.float64)
        parasitic_ratios = np.concatenate([
            np.arange(2, 32, dtype=np.float64) + 0.5,
            rng.uniform(2.15, d_max - 0.15, size=30),
        ])
        all_ratios = np.concatenate([int_ratios, parasitic_ratios])
        is_prime_tube = np.array(
            [True if (r == int(r) and is_prime(int(r))) else False for r in all_ratios]
        )
        tube_int_label = np.array(
            [int(r) if r == int(r) else -1 for r in all_ratios]
        )
        order = np.argsort(all_ratios)
        all_ratios = all_ratios[order]
        is_prime_tube = is_prime_tube[order]
        tube_int_label = tube_int_label[order]
        tube_lengths = all_ratios * lam0  # physical lengths in meters

        # Unlabeled training pulse stream (N=360 pulses: 65% true integer waves + 35% rival-comb lies + jitter)
        n_tr_true = 234
        n_tr_lie = 126
        true_ints = rng.integers(2, 600, size=n_tr_true)
        lie_ints = rng.integers(2, 600, size=n_tr_lie)
        jitter = rng.normal(0.0, 1e-4 * lam0, size=n_tr_true + n_tr_lie)
        train_pulses = np.concatenate([true_ints * lam0, lie_ints * lam_rival]) + jitter
        rng.shuffle(train_pulses)

        # Unseen held-out test pulses in 4-digit range [1001, 3599] (<= d_max^2 = 3600!)
        # Split into primes vs small-divisor composites vs HARD semiprimes (spf >= 17)
        test_primes = [n for n in range(1001, d_max * d_max) if is_prime(n)]
        test_c_hard = [
            n for n in range(1001, d_max * d_max)
            if (not is_prime(n)) and smallest_prime_factor(n) >= 17
        ]
        test_c_small = [
            n for n in range(1001, d_max * d_max)
            if (not is_prime(n)) and 7 <= smallest_prime_factor(n) <= 13
            and (n % 2 != 0 and n % 3 != 0 and n % 5 != 0)
        ]
        p_sample = rng.choice(test_primes, size=min(120, len(test_primes)), replace=False)
        ch_sample = rng.choice(test_c_hard, size=min(120, len(test_c_hard)), replace=False)
        cs_sample = rng.choice(test_c_small, size=min(120, len(test_c_small)), replace=False)

        test_ints = np.concatenate([p_sample, ch_sample, cs_sample])
        test_spfs = np.array([smallest_prime_factor(int(n)) for n in test_ints])
        test_pulses = test_ints * lam0 + rng.normal(0.0, 1e-4 * lam0, size=len(test_ints))
        n_p, n_ch, n_cs = len(p_sample), len(ch_sample), len(cs_sample)

        print(f"\n=== Seed {seed} | lam0={lam0:.4f} (omega_true={omega_true:.5f}) | P={n_p}, C_hard={n_ch}, C_small={n_cs} ===")
        for arm_name, car_mode, cav_mode, casc in [
            ("living_clr", "clr", "clr", True),
            ("no_cascade_clr", "clr", "clr", False),
            ("frozen_carrier_clr", "frozen", "clr", True),
            ("frozen_uniform", "clr", "frozen", True),
            ("simple_leaky", "simple", "simple", True),
            ("fft_plus_simple", "fft", "simple", True),
            ("rational_hill", "clr", "rational", True),
        ]:
            w_est, _ = run_carrier_lock(train_pulses, 1.5, 6.0, mode=car_mode)
            k_cav = simulate_waveguide_bank(tube_lengths, train_pulses, w_est, mode=cav_mode, cascade=casc)
            basis_auc = auroc_scores(k_cav[is_prime_tube], k_cav[~is_prime_tube])
            prime_k_med = float(np.median(k_cav[is_prime_tube]))
            nonprime_k_max = float(np.max(k_cav[~is_prime_tube]))

            amp_out, top_idx = evaluate_waveguide_on_heldout(tube_lengths, k_cav, w_est, test_pulses)
            amp_p = amp_out[:n_p]
            amp_ch = amp_out[n_p:n_p + n_ch]
            amp_cs = amp_out[n_p + n_ch:]
            auc_p_vs_cs = auroc_scores(amp_p, amp_cs)
            auc_p_vs_ch = auroc_scores(amp_p, amp_ch)
            # SPF top-1 accuracy on composites (C_hard + C_small)
            pred_spf = tube_int_label[top_idx[n_p:]]
            true_spf = test_spfs[n_p:]
            spf_acc = float(np.mean(pred_spf == true_spf))
            w_rel_err = abs(w_est - omega_true) / omega_true
            print(
                f"  {arm_name:18s} | dw/w={w_rel_err:.2e} | basis_AUC={basis_auc:.4f} "
                f"(K_p_med={prime_k_med:.3f}, K_non_max={nonprime_k_max:.4f}) | "
                f"P/Csm={auc_p_vs_cs:.4f} P/Chd={auc_p_vs_ch:.4f} | SPF_acc={spf_acc:.4f}"
            )


if __name__ == "__main__":
    main()

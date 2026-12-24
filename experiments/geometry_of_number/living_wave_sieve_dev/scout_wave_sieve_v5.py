"""DEV Scout v5 for R-J6: Full Training-Range Coverage (N_train >= D_max^2) + Realistic Wave Noise + Panel B Shift."""
from __future__ import annotations

import math
import numpy as np
from experiments.geometry_of_number.living_wave_sieve_dev.scout_wave_sieve_v4 import (
    auroc_scores,
    evolve_tube_irises,
    is_prime,
    lock_carrier,
    passive_physical_readout,
    smallest_prime_factor,
)


def main() -> None:
    d_max = 45  # d_max^2 = 2025 -> covers all 4-digit primes & C_hard in [1001..2024]!
    primes_d = [d for d in range(2, d_max + 1) if is_prime(d)]
    print(f"D_max={d_max} ({len(primes_d)} primes: {primes_d}), D_max^2={d_max*d_max}")

    print("\n================ PANEL A: 40% RIVAL-COMB CORRUPTION + REALISTIC 10% WAVELENGTH NOISE (360 TUBES) ================")
    for seed in [1200001, 1200002, 1200003]:
        rng = np.random.default_rng(seed)
        lam0 = float(rng.uniform(1.4, 2.7))
        omega_true = 2.0 * math.pi / lam0
        lam_rival = lam0 * float(rng.choice([math.sqrt(2.0) * 0.79, math.pi / 2.41]))

        # 360 unlabeled physical tubes: 14 primes + 30 composites + 316 non-integer continuum/defect tubes!
        int_ratios = np.arange(2, d_max + 1, dtype=np.float64)
        defect_ratios = np.concatenate([
            np.arange(2, 45, dtype=np.float64) + 0.5,
            np.arange(2, 45, dtype=np.float64) + 0.25,
            np.arange(2, 45, dtype=np.float64) + 0.75,
            rng.uniform(2.03, d_max - 0.03, size=187),
        ])
        all_ratios = np.concatenate([int_ratios, defect_ratios])
        is_p_tube = np.array([bool(r == int(r) and is_prime(int(r))) for r in all_ratios])
        t_label = np.array([int(r) if r == int(r) else -1 for r in all_ratios])
        order = np.argsort(all_ratios)
        all_ratios, is_p_tube, t_label = all_ratios[order], is_p_tube[order], t_label[order]
        tube_lengths = all_ratios * lam0

        # Split [2..2024] strictly into disjoint TRAIN pool and TEST pool!
        test_p_all = [n for n in range(500, d_max * d_max) if is_prime(n)]
        test_ch_all = [n for n in range(500, d_max * d_max) if (not is_prime(n)) and smallest_prime_factor(n) >= 17]
        test_cs_all = [n for n in range(500, d_max * d_max) if (not is_prime(n)) and 7 <= smallest_prime_factor(n) <= 13 and math.gcd(n, 30) == 1]

        test_p = rng.choice(test_p_all, size=min(80, len(test_p_all)), replace=False)
        test_ch = rng.choice(test_ch_all, size=min(80, len(test_ch_all)), replace=False)
        test_cs = rng.choice(test_cs_all, size=min(80, len(test_cs_all)), replace=False)
        heldout_set = set(int(x) for x in np.concatenate([test_p, test_ch, test_cs]))
        train_pool = np.array([n for n in range(2, d_max * d_max) if n not in heldout_set], dtype=np.int64)

        # 900 unlabeled pulses (60% true from disjoint train_pool, 40% rival comb) + 10% wavelength jitter!
        n_tr, n_lie = 540, 360
        jitter_sd = 0.10 * lam0  # 10% of a fundamental wavelength physical noise!
        tr_pulses = np.concatenate([
            rng.choice(train_pool, size=n_tr, replace=True) * lam0,
            rng.integers(2, d_max * d_max, size=n_lie) * lam_rival,
        ]) + rng.normal(0.0, jitter_sd, size=n_tr + n_lie)
        rng.shuffle(tr_pulses)

        test_ints = np.concatenate([test_p, test_ch, test_cs])
        n_p, n_ch, n_cs = len(test_p), len(test_ch), len(test_cs)
        test_spfs = np.array([smallest_prime_factor(int(n)) for n in test_ints])
        test_pulses = test_ints * lam0 + rng.normal(0.0, jitter_sd, size=len(test_ints))

        print(f"\n--- Seed {seed} | lam0={lam0:.4f} | 360 tubes ({int(np.sum(is_p_tube))} prime, {int(np.sum(~is_p_tube))} non-prime) | P={n_p}, Chd={n_ch}, Csm={n_cs} ---")
        k_settled_clr = None
        for name, car_m, cav_m, casc in [
            ("living_clr", "clr", "clr", True),
            ("no_cascade_clr", "clr", "clr", False),
            ("frozen_carrier_clr", "frozen", "clr", True),
            ("frozen_uniform", "clr", "frozen", True),
            ("simple_leaky_pos", "simple", "simple_pos", True),
            ("simple_leaky_ac", "simple", "simple_ac", True),
            ("fft_plus_simple_pos", "fft", "simple_pos", True),
            ("rational_pade_twin", "rational", "rational", True),
        ]:
            w_est, k_car = lock_carrier(tr_pulses, mode=car_m)
            k_cav = evolve_tube_irises(tube_lengths, tr_pulses, k_car, w_est, mode=cav_m, cascade=casc, r_cav=28.0)
            if name == "living_clr":
                k_settled_clr = k_cav.copy()

            b_auc = auroc_scores(k_cav[is_p_tube], k_cav[~is_p_tube])
            kp_sum = float(np.sum(k_cav[is_p_tube]))
            kn_sum = float(np.sum(k_cav[~is_p_tube]))
            purity = kp_sum / max(kp_sum + kn_sum, 1e-30)

            sil, top_idx = passive_physical_readout(tube_lengths, k_cav, test_pulses)
            auc_ps = auroc_scores(sil[:n_p], sil[n_p + n_ch:])
            auc_ph = auroc_scores(sil[:n_p], sil[n_p:n_p + n_ch])
            spf_acc = float(np.mean(t_label[top_idx[n_p:]] == test_spfs[n_p:]))
            dw = abs(w_est - omega_true) / omega_true
            print(
                f"  {name:20s} | dw/w={dw:.2e} | basis_AUC={b_auc:.4f} purity={purity:.4f} "
                f"(sum_Kp={kp_sum:5.2f}, sum_Knon={kn_sum:6.2f}) | "
                f"P/Csm={auc_ps:.4f} P/Chd={auc_ph:.4f} | SPF={spf_acc:.4f}"
            )

        assert k_settled_clr is not None
        k_scram = rng.permutation(k_settled_clr)
        sil_s, top_s = passive_physical_readout(tube_lengths, k_scram, test_pulses)
        print(
            f"  {'scrambled_bonds':20s} | causal fork  | P/Csm={auroc_scores(sil_s[:n_p], sil_s[n_p + n_ch:]):.4f} "
            f"P/Chd={auroc_scores(sil_s[:n_p], sil_s[n_p:n_p + n_ch]):.4f} | SPF={float(np.mean(t_label[top_s[n_p:]] == test_spfs[n_p:])):.4f}"
        )

    print("\n================ PANEL B: NON-STATIONARY MEDIUM SHIFT (lam_1 -> lam_2) ON FIXED TUBE BANK ================")
    for seed in [1200001, 1200002, 1200003]:
        rng = np.random.default_rng(seed + 50)
        lam1 = float(rng.uniform(1.5, 2.0))
        lam2 = lam1 * 1.37
        int_r = np.arange(2, d_max + 1, dtype=np.float64)
        L_m1 = int_r * lam1
        L_m2 = int_r * lam2
        L_def = rng.uniform(2.0 * lam1, 44.0 * lam2, size=220)
        tubes = np.concatenate([L_m1, L_m2, L_def])
        lab_m2 = np.concatenate([np.full(len(int_r), -1), int_r.astype(int), np.full(220, -1)])
        isp_m2 = np.array([bool(l > 0 and is_prime(int(l))) for l in lab_m2])
        ord_b = np.argsort(tubes)
        tubes, lab_m2, isp_m2 = tubes[ord_b], lab_m2[ord_b], isp_m2[ord_b]

        tp_all = [n for n in range(400, d_max * d_max) if is_prime(n)]
        tch_all = [n for n in range(400, d_max * d_max) if (not is_prime(n)) and smallest_prime_factor(n) >= 13 and math.gcd(n, 30) == 1]
        tp = rng.choice(tp_all, size=min(75, len(tp_all)), replace=False)
        tch = rng.choice(tch_all, size=min(75, len(tch_all)), replace=False)
        held2 = set(int(x) for x in np.concatenate([tp, tch]))
        tr_pool2 = np.array([n for n in range(2, d_max * d_max) if n not in held2], dtype=np.int64)

        jsd1, jsd2 = 0.08 * lam1, 0.08 * lam2
        p1 = rng.choice(tr_pool2, size=480, replace=True) * lam1 + rng.normal(0.0, jsd1, size=480)
        p2 = rng.choice(tr_pool2, size=480, replace=True) * lam2 + rng.normal(0.0, jsd2, size=480)
        p_all = np.concatenate([p1, p2])

        t_ints = np.concatenate([tp, tch])
        np2 = len(tp)
        t_spfs = np.array([smallest_prime_factor(int(n)) for n in t_ints])
        t_pulses = t_ints * lam2 + rng.normal(0.0, jsd2, size=len(t_ints))

        w1, kc1 = lock_carrier(p1, mode="clr")
        k_ep1 = evolve_tube_irises(tubes, p1, kc1, w1, mode="clr", cascade=True, r_cav=28.0)
        w2, kc2 = lock_carrier(p2, mode="clr")
        k_ep2_shifted = evolve_tube_irises(tubes, p2, kc2, w2, mode="clr", cascade=True, k_init=k_ep1, k_obs_seed=0.005, r_cav=28.0)

        k_ep1_un = evolve_tube_irises(tubes, p1, kc1, w1, mode="clr_unshifted", cascade=True, r_cav=28.0)
        k_ep2_un = evolve_tube_irises(tubes, p2, kc2, w2, mode="clr_unshifted", cascade=True, k_init=k_ep1_un, r_cav=28.0)

        w_batch, kc_b = lock_carrier(p_all, mode="fft")
        k_batch_fft = evolve_tube_irises(tubes, p_all, kc_b, w_batch, mode="simple_pos", cascade=True, r_cav=28.0)

        ws1, kcs1 = lock_carrier(p1, mode="simple")
        ks1 = evolve_tube_irises(tubes, p1, kcs1, ws1, mode="simple_pos", cascade=True, r_cav=28.0)
        ws2, kcs2 = lock_carrier(p2, mode="simple")
        ks2 = evolve_tube_irises(tubes, p2, kcs2, ws2, mode="simple_pos", cascade=True, k_init=ks1, r_cav=28.0)

        print(f"\n--- Panel B Seed {seed} | lam1={lam1:.3f} -> lam2={lam2:.3f} | N_p={np2}, N_ch={len(tch)} ---")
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
            p_auc = auroc_scores(sil[:np2], sil[np2:])
            spf = float(np.mean(lab_m2[tidx[np2:]] == t_spfs[np2:]))
            print(f"  {bname:22s} | basis_AUC={b_auc:.4f} purity={pur:.4f} | Ep2_P/Chd={p_auc:.4f} | Ep2_SPF={spf:.4f}")


if __name__ == "__main__":
    main()

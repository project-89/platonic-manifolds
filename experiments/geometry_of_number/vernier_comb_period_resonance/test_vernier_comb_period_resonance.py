"""Deterministic unit tests for Experiment R-J12 (strictly DEV seeds < 1900000)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import (
    VERNIER_MODULI,
    airy_zero_dc,
    airy_zero_dc_deriv,
    clr_drift,
    crt_solve_subset,
    debye_waller_horizon,
    estimate_pilot_timing_error,
    run_jm_metriplectic_ode,
    solve_vernier_byzantine_consensus,
    verify_first_laws_gate1,
)
from score import auroc_binary, exact_paired_sign_test, match_peaks_f1_and_err
from worlds import (
    CONFIRM_GATE1_SEEDS,
    CONFIRM_GATE2_SEEDS,
    CONFIRM_GATE3_SEEDS,
    CONFIRM_GATE4_SEEDS,
    DEV_GATE1_SEEDS,
    DEV_GATE2_SEEDS,
    DEV_GATE3_SEEDS,
    DEV_GATE4_SEEDS,
    generate_resolution_wall_world,
    generate_vernier_byzantine_world,
)


class TestVernierCombPeriodResonance(unittest.TestCase):
    def test_seed_disjointness_and_boundaries(self) -> None:
        dev = set(DEV_GATE1_SEEDS) | set(DEV_GATE2_SEEDS) | set(DEV_GATE3_SEEDS) | set(DEV_GATE4_SEEDS)
        conf = set(CONFIRM_GATE1_SEEDS) | set(CONFIRM_GATE2_SEEDS) | set(CONFIRM_GATE3_SEEDS) | set(CONFIRM_GATE4_SEEDS)
        self.assertTrue(all(s < 1900000 for s in dev))
        self.assertTrue(all(s >= 1900000 for s in conf))
        self.assertEqual(len(dev & conf), 0)
        self.assertEqual(len(conf), 4 + 24 + 24 + 16)

    def test_first_laws_gate1_machine_precision(self) -> None:
        fl = verify_first_laws_gate1()
        self.assertLessEqual(fl["max_ej_err"], 1e-12)
        self.assertLessEqual(fl["max_koopman_err"], 1e-12)
        self.assertLessEqual(fl["max_fold_err"], 1e-8)
        self.assertLessEqual(fl["max_ortho_err"], 1e-13)
        self.assertEqual(fl["lorentz_starve_ok"], 1.0)
        self.assertEqual(fl["crt_roundtrip_err"], 0.0)
        self.assertEqual(fl["million_witness_ok"], 1.0)
        self.assertLessEqual(fl["debye_horizon_err"], 1e-12)
        self.assertEqual(fl["debye_sign_ok"], 1.0)
        self.assertLessEqual(fl["rayleigh_zero_err"], 1e-13)
        self.assertGreaterEqual(fl["sub_rayleigh_min"], 0.50)
        self.assertLessEqual(fl["airy_deriv_fd_err"], 1e-8)
        self.assertLessEqual(fl["airy_int_err"], 1e-13)

    def test_jm_metriplectic_ode_ascent_and_restore(self) -> None:
        out_p = run_jm_metriplectic_ode(17, 1400051, dt=0.05, n_steps=80)
        out_q = run_jm_metriplectic_ode(17, 1400051, dt=0.0125, n_steps=320)
        self.assertEqual(out_p["work_auto"], 0.0)
        self.assertLessEqual(out_p["ej_ode_drift"], 1e-12)
        self.assertGreater(out_p["k_min"], 1e-4)
        self.assertGreater(out_p["min_df_m"], 0.0)
        self.assertLessEqual(out_q["bal_err"], 1e-4)
        self.assertEqual(out_p["restore_diff"], 0.0)

    def test_crt_million_roundtrip_and_debye_waller_biconditional(self) -> None:
        c5 = (17, 19, 23, 29, 31)
        for x in (0, 42, 500_001, 999_999, 6_678_670):
            rec, M = crt_solve_subset(c5, tuple(x % m for m in c5))
            self.assertEqual(M, 6_678_671)
            self.assertEqual(rec, x)
        n_max = debye_waller_horizon(3.33e-6, 1.0, 6.92)
        self.assertAlmostEqual(debye_waller_horizon(3.33e-6 / 4.0, 1.0, 6.92), 4.0 * n_max, places=8)
        c_sup = math.exp(-0.5 * (2.0 * math.pi * (1.2 * n_max) * 3.33e-6) ** 2)
        self.assertLess(clr_drift(0.5, 6.92, c_sup, 1.0), 0.0)

    def test_airy_zero_dc_and_stats_helpers(self) -> None:
        self.assertAlmostEqual(airy_zero_dc(0.94, 0.0), 1.0, places=13)
        self.assertAlmostEqual(airy_zero_dc_deriv(0.94, 0.0), 0.0, places=13)
        self.assertEqual(auroc_binary(np.array([0.9, 0.8, 0.1, 0.2]), np.array([True, True, False, False])), 1.0)
        f1, err = match_peaks_f1_and_err([0.2501, 0.5200, 0.8702], [0.25, 0.52, 0.87], tol_abs=0.01)
        self.assertEqual(f1, 1.0)
        self.assertLess(err, 1e-3)
        st = exact_paired_sign_test([1.0] * 16, [0.0] * 16)
        self.assertEqual(st["wins"], 16)
        self.assertAlmostEqual(st["p_raw"], 1.0 / (2 ** 16), places=15)

    def test_world_determinism_on_dev_seed(self) -> None:
        w1 = generate_vernier_byzantine_world(1400101)
        w2 = generate_vernier_byzantine_world(1400101)
        self.assertEqual(w1.n_true, w2.n_true)
        self.assertEqual(w1.jammed_comb, w2.jammed_comb)
        for l_i in range(len(VERNIER_MODULI)):
            self.assertTrue(np.array_equal(w1.y_obs[l_i], w2.y_obs[l_i]))

    def test_byzantine_horizon_gate_and_blind_pilot_controller(self) -> None:
        # Out-of-horizon alias regression check (Theorem 7 domain premise 0 <= n_hat < 1_000_000)
        for dev_seed in (1400108, 1400123):
            w = generate_vernier_byzantine_world(dev_seed)
            residues = [
                int((w.n_evil if l_i == w.jammed_comb else w.n_true) % m)
                for l_i, m in enumerate(w.moduli)
            ]
            cons = solve_vernier_byzantine_consensus(w.moduli, residues, mode="living_clr")
            self.assertEqual(cons["n_pred"], w.n_true)
            self.assertGreater(cons["bond_ratio"], 10.0)
        # Blind closed-loop pilot controller shrinks common-mode jitter ~kappa-fold, NOT uncorrelated white jitter
        rw = generate_resolution_wall_world(1400301)
        dt_hat_c = estimate_pilot_timing_error(rw.y_pilot_common[0], rw.f_pilot_ref)
        dt_hat_w = estimate_pilot_timing_error(rw.y_pilot_white[0], rw.f_pilot_ref)
        std_raw = float(np.std(rw.dt_super_common_tot[0]))
        std_act = float(np.std(rw.dt_super_common_tot[0] - dt_hat_c))
        std_whi = float(np.std(rw.dt_super_white_tot[0] - dt_hat_w))
        self.assertLess(std_act, 0.35 * std_raw)
        self.assertGreater(std_whi, 1.15 * std_raw)


if __name__ == "__main__":
    unittest.main()

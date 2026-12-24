"""Offline unit and mathematical invariant test suite for Experiment R-J6 (living_wave_sieve).

Uses unittest assertions exclusively (zero bare `assert`) so every check executes identically under
both `python3 -B` and `python3 -B -O`.
"""
from __future__ import annotations

import math
import unittest
import numpy as np

from experiments.geometry_of_number.living_wave_sieve.physics import (
    ManyBodyConformalParams,
    WaveguideSieveParams,
    airy_pos,
    airy_zero_dc,
    audit_manybody_autonomous_and_rk2,
    audit_waveguide_ode,
    bessel_r0,
    shifted_clr_cost,
    shifted_clr_slope,
    solve_schur_hookean_collective_mode,
    stormer_verlet_wave,
    verify_first_laws,
)
from experiments.geometry_of_number.living_wave_sieve.run import BUNDLE_FILES, compute_bundle_digests
from experiments.geometry_of_number.living_wave_sieve.score import apply_holm, paired_test
from experiments.geometry_of_number.living_wave_sieve.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    assert_disjoint_splits,
    is_prime,
    make_manybody_anonymous_world,
    make_medium_shift_world,
    make_waveguide_device_world,
)


class TestLivingWaveSieve(unittest.TestCase):
    def test_seed_namespace_and_world_disjointness(self) -> None:
        assert_disjoint_splits()
        self.assertEqual(len(set(ALL_PRODUCTION_SEEDS) & set(DEV_SEEDS)), 0)
        self.assertTrue(all(s >= 1300000 for s in ALL_PRODUCTION_SEEDS))

        w_mb = make_manybody_anonymous_world(1200001, W=56, frac_lie=0.25, holdout_frac=0.06)
        obs_set = {tuple(int(x) for x in row) for row in w_mb.obs_edges}
        held_set = {tuple(int(x) for x in row) for row in w_mb.held_edges}
        self.assertEqual(len(obs_set & held_set), 0)
        # Verify ZERO x5, x7, x11 channels exist among true edges!
        true_obs = w_mb.obs_edges[~w_mb.is_lie]
        for s, d, _o in np.concatenate([true_obs, w_mb.held_edges], axis=0):
            ns, nd = int(w_mb.true_int[int(s)]), int(w_mb.true_int[int(d)])
            valid = (nd - ns in (1, 2, 3, 5)) or (nd == 2 * ns) or (nd == 3 * ns)
            self.assertTrue(valid, f"Unexpected arithmetic relation ({ns} -> {nd})")

        w_wg = make_waveguide_device_world(1200001, d_max=53)
        self.assertEqual(len(w_wg.tubes), 300)
        self.assertEqual(int(np.sum(w_wg.is_prime_tube)), 16)
        self.assertTrue(np.all(np.diff(w_wg.tubes) >= 0.0))

        w_ms = make_medium_shift_world(1200001, d_max=45)
        self.assertEqual(len(w_ms.tubes), 308)
        self.assertEqual(int(np.sum(w_ms.is_ep2_prime)), 14)
        self.assertAlmostEqual(w_ms.lam2 / w_ms.lam1, 1.37, places=12)

    def test_airy_stormer_verlet_and_subharmonic_first_laws(self) -> None:
        fl = verify_first_laws(1200001)
        self.assertLessEqual(fl["airy_zero_cos_err"], 1e-14)
        self.assertLessEqual(fl["airy_bridge_err"], 1e-14)
        self.assertLessEqual(fl["airy_dc_integral_err"], 1e-14)
        self.assertEqual(fl["sqrt_cone_mismatches"], 0.0)
        self.assertLessEqual(fl["octave_break_err"], 1e-13)
        self.assertLessEqual(fl["sv_det_err"], 1e-14)
        self.assertLessEqual(fl["sv_shadow_dh_max"], 1e-12)
        self.assertLessEqual(fl["sv_order_ratio"], 0.28)

    def test_shifted_clr_cost_derivative_and_schur_hookean_clean_crystal(self) -> None:
        ks = np.array([0.05, 0.40, 1.35, 2.80], dtype=np.float64)
        eps = 1e-6
        for k_obs in (0.0, 0.015):
            fd = (shifted_clr_cost(ks + eps, 5.0, k_obs) - shifted_clr_cost(ks - eps, 5.0, k_obs)) / (2.0 * eps)
            ex = shifted_clr_slope(ks, 5.0, k_obs)
            self.assertLessEqual(float(np.max(np.abs(fd - ex))), 1e-9)

        # Clean graph with an isolated orphan site (vertex 43) must still recover bonded integers to < 1e-3
        W = 56
        edges_list = []
        for oi, st in enumerate((1, 2, 3, 5)):
            for n in range(1, W - st + 1):
                if n != 43 and (n + st) != 43:
                    edges_list.append((n - 1, n + st - 1, oi))
        for oi, mu in ((4, 2), (5, 3)):
            for n in range(1, W // mu + 1):
                if n != 43 and (mu * n) != 43:
                    edges_list.append((n - 1, mu * n - 1, oi))
        edges = np.array(edges_list, dtype=np.int64)
        x_init = np.arange(1, W + 1, dtype=np.float64)
        lam_init = np.array([0.0, 0.0, 0.0, 0.0, 0.62, 0.98], dtype=np.float64)
        r_rec = solve_schur_hookean_collective_mode(W, 6, edges, x_init, lam_init, np.ones(len(edges)), n_iter=400)
        bonded = np.arange(W) != 42
        self.assertLessEqual(float(np.max(np.abs(r_rec[bonded] - x_init[bonded]))), 1e-3)

    def test_autonomous_ascent_and_bundle_digests(self) -> None:
        w_mb = make_manybody_anonymous_world(1200002, W=56, frac_lie=0.25, holdout_frac=0.06)
        aud_c = audit_manybody_autonomous_and_rk2(w_mb.W, w_mb.M_op, w_mb.obs_edges, 1200002, ManyBodyConformalParams())
        self.assertGreater(aud_c["K_min"], 0.0)
        self.assertGreaterEqual(aud_c["min_dF_auto"], -1e-6)
        self.assertLessEqual(aud_c["balance_err"], 1e-4)
        self.assertEqual(aud_c["restore_F_diff"], 0.0)
        self.assertLessEqual(aud_c["refine_ratio"], 0.30)

        w_wg = make_waveguide_device_world(1200002, d_max=53)
        aud_w = audit_waveguide_ode(w_wg.tubes, w_wg.train_pulses, w_wg.omega_true, WaveguideSieveParams())
        self.assertGreaterEqual(aud_w["min_dF_auto"], -1e-6)
        self.assertLessEqual(aud_w["balance_err"], 1e-4)
        self.assertLessEqual(aud_w["cascade_refine_ratio"], 0.35)

        per_file, bundle_sha = compute_bundle_digests()
        self.assertEqual(len(per_file), len(BUNDLE_FILES))
        self.assertEqual(len(bundle_sha), 64)

        t1 = paired_test(np.ones(24), np.zeros(24), "unit_win", True, "mean")
        t2 = paired_test(np.zeros(24), np.ones(24), "unit_loss", True, "mean")
        holm = apply_holm([t1, t2])
        self.assertLess(holm[0]["p_holm"], 1e-5)
        self.assertEqual(holm[1]["p_holm"], 1.0)


if __name__ == "__main__":
    unittest.main()

"""Deterministic unit tests for Experiment R-J17 (runnable under both -B and -B -O)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import (
    R_U1,
    alpha_from_screening_ratio,
    clr_cost_u1,
    clr_equilibrium_u1,
    evaluate_task,
    run_autonomous_ode_gate1,
    screening_mu_from_alpha,
    verify_spot_checks_gate1,
)
from score import exact_auroc, exact_sign_test_one_sided, holm_adjust
from worlds import assert_disjoint_splits, get_tasks


class TestInfiniteDrumheadRecovery(unittest.TestCase):
    def test_disjoint_splits_and_counts(self) -> None:
        assert_disjoint_splits()
        dev = get_tasks(smoke=True)
        conf = get_tasks(smoke=False)
        self.assertGreater(len(conf), len(dev))
        self.assertEqual(len([t for t in conf if t["gate"] == "G2"]), 36)
        self.assertEqual(len([t for t in conf if t["gate"] == "G3A_1D"]), 80)
        self.assertEqual(len([t for t in conf if t["gate"] == "G3A_2D"]), 48)
        self.assertEqual(len([t for t in conf if t["gate"] == "G3B"]), 16)
        self.assertEqual(len([t for t in conf if t["gate"] == "G4A"]), 18)
        self.assertEqual(len([t for t in conf if t["gate"] == "G4B"]), 16)

    def test_clr_equilibrium_and_cost_derivative(self) -> None:
        K_star = clr_equilibrium_u1(1.0, 6.0)
        self.assertGreater(K_star, 2.0)
        self.assertLess(abs(float(R_U1(K_star)) - 2.0 * K_star / 6.0), 1e-13)
        # Finite-difference check of U_r'(K) == 2*K / (r * R_U1(K))
        eps = 1e-6
        for kv in (0.15, 1.0, 2.5):
            dU = float((clr_cost_u1(np.array([kv + eps]), 6.0)[0] - clr_cost_u1(np.array([kv - eps]), 6.0)[0]) / (2.0 * eps))
            exact = (2.0 * kv) / (6.0 * float(R_U1(kv)))
            self.assertLess(abs(dU - exact), 1e-9)

    def test_screening_length_inversion(self) -> None:
        for b in (8, 16, 32):
            for u in (0.5, 1.0, 2.0, 4.0, 8.0):
                al = alpha_from_screening_ratio(b, u)
                # Verify exact mean-field formula alpha = 1 - 1 / cosh(u / b) for g_p = 2*alpha*K*, g_s = (1-alpha)*K*
                self.assertLess(abs(al - (1.0 - 1.0 / math.cosh(u / b))), 1e-14)
                mu = screening_mu_from_alpha(al)
                self.assertLess(abs(b * mu - u), 1e-12)

    def test_gate1_spot_checks_and_ode(self) -> None:
        spot = verify_spot_checks_gate1()
        self.assertLessEqual(spot["rigid_washout_err"], 1e-13)
        self.assertLessEqual(spot["schur_formula_err"], 1e-13)
        self.assertGreaterEqual(spot["min_log_time_drop"], 0.50)
        self.assertLessEqual(spot["gauge_inv_err"], 1e-13)
        self.assertEqual(spot["dirichlet_mono_ok"], 1.0)
        self.assertLessEqual(spot["feshbach_id_err"], 1e-12)
        self.assertLessEqual(spot["ab_recip_err"], 1e-12)
        self.assertLessEqual(spot["screened_rec_err"], 1e-12)
        ode = run_autonomous_ode_gate1(10, 230001)
        self.assertEqual(ode["work_auto"], 0.0)
        self.assertEqual(ode["restore_diff"], 0.0)
        self.assertLessEqual(ode["tk_bal_quarter"], 1e-4)
        self.assertLessEqual(ode["jm_norm_drift"], 1e-12)

    def test_deterministic_task_replay_and_stats(self) -> None:
        t_g3b = {"gate": "G3B", "N": 64, "M": 8, "seed": 230401, "smoke": True}
        r1, a1 = evaluate_task(t_g3b)
        r2, a2 = evaluate_task(t_g3b)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["static_pp_diff"], 0.0)
        self.assertLessEqual(r1["nr_exact_cut"], 1e-13)
        self.assertTrue(np.array_equal(a1["g3b_s230401_nr_curves"], a2["g3b_s230401_nr_curves"]))
        self.assertEqual(exact_auroc([2.0, 3.0], [0.0, 1.0]), 1.0)
        self.assertEqual(exact_auroc([1.0, 1.0], [1.0, 1.0]), 0.5)
        w, l, t, p = exact_sign_test_one_sided([1.0] * 10)
        self.assertEqual((w, l, t), (10, 0, 0))
        self.assertAlmostEqual(p, 1.0 / 1024.0, places=14)
        adj = holm_adjust({"a": 0.01, "b": 0.04})
        self.assertAlmostEqual(adj["a"], 0.02, places=14)
        self.assertAlmostEqual(adj["b"], 0.04, places=14)


if __name__ == "__main__":
    unittest.main()

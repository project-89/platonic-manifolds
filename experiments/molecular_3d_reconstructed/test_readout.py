"""Synthetic M3D-04 tests. No archived reaction outcomes."""

import unittest

import numpy as np

from .native_atlas import neighbors
from .native_summary import FAMILIES, METHODS
from .readout import BETA_MAX, LIVE, concentration, continuous_weights, hard_weights, predict
from .readout_summary import balanced, components, decisions


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(652)
        self.matrix = self.rng.uniform(-1, 1, (8, 60))

    def test_two_levels_have_known_solution(self):
        # Five copies of each higher value and fifteen lower ones.
        # 5*w + 15*v = 1 and 5*w² + 15*v² = .1.
        top = (1 + np.sqrt(3)) / 20
        low = (1 - 5 * top) / 15
        w, beta, cap = continuous_weights(np.array([[1.] * 5 + [0.] * 15]))
        self.assertFalse(cap[0])
        self.assertAlmostEqual(beta[0], np.log(top / low))
        np.testing.assert_allclose(w[0], [top] * 5 + [low] * 15, atol=1e-14)

    def test_uniform_and_more_than_ten_tied_maxima(self):
        s = np.array([[.2] * 15, [1.] * 12 + [.1] * 3])
        w, b, cap = continuous_weights(s)
        self.assertTrue(np.all(b == BETA_MAX) and np.all(cap))
        np.testing.assert_allclose(concentration(w), [15., 12.])

    def test_query_isolation_and_reference_permutation(self):
        w, b, cap = continuous_weights(self.matrix)
        self.assertFalse(cap.any())
        np.testing.assert_allclose(concentration(w), 10., atol=1e-12, rtol=0)
        np.testing.assert_array_equal(w[:1], continuous_weights(self.matrix[:1])[0])
        perm = self.rng.permutation(60)
        shuffled = continuous_weights(self.matrix[:, perm])[0]
        np.testing.assert_allclose(w[:, perm], shuffled, rtol=0, atol=1e-14)
        np.testing.assert_allclose(w, continuous_weights(self.matrix * 8 + 4)[0], atol=1e-14)

    def test_ties_fractional_and_matched(self):
        sim = np.array([[1.] * 8 + [.5] * 4 + [.1] * 8])
        y = self.rng.normal(size=20)
        hard = hard_weights(sim)
        np.testing.assert_allclose(hard @ y, neighbors(sim, y), atol=1e-15)
        np.testing.assert_allclose(hard[0, 8:12], .05)
        self.assertGreater(concentration(hard)[0], 10)
        self.assertAlmostEqual(concentration(continuous_weights(sim)[0])[0], 10.)

    def test_sensitivity_is_not_a_gain(self):
        s = self.matrix[:2]
        w = continuous_weights(s)[0]
        y = self.rng.normal(size=60)
        delta = abs(np.diff(w @ y)[0])
        self.assertLessEqual(delta, np.ptp(y) * abs(w[0] - w[1]).sum() / 2)
        truth = neighbors(s, y).reshape(1, 2)
        err = components((w @ y).reshape(1, 2), truth, 1.)[0]
        self.assertGreater(err[0], 0.)
        self.assertAlmostEqual(err[0], err[1] + err[2])

    def test_all_arms_and_original_order(self):
        sim = self.rng.normal(size=(76, 60))
        y = self.rng.normal(size=60)
        fold = dict(family="substitution", seed=1, train=[], test=["R3", "R6"])
        cell = predict(fold, {k: sim for k in METHODS}, y)
        self.assertEqual(len(cell["predictions"]), 33)
        block = cell["predictions"][LIVE]
        pred = np.array(block["R3"] + block["R6"]).ravel()
        np.testing.assert_allclose(pred, np.array(cell["weights"]["soft"]) @ y)
        self.assertTrue(np.all((pred >= min(y)) & (pred <= max(y))))

    def test_family_weights(self):
        vals = {rid: 0. for rows in FAMILIES.values() for rid in rows}
        vals["R6"] = 1.
        self.assertAlmostEqual(balanced(vals), .1)

    def test_nested_decisions(self):
        hard = {LIVE: dict(families=dict.fromkeys(FAMILIES, 0.)), "previous/direct": dict(skill=0.)}
        soft = {m: dict(skill=-.1) for m in METHODS}
        soft[LIVE] = dict(skill=.2, families=dict.fromkeys(FAMILIES, .2))
        gains = {g: dict(total=.2, contrast=.1) for g in ("all", "unchanged")}
        cap = dict.fromkeys(METHODS, 0)

        def run():
            return decisions(hard, soft, gains, cap, 0.)

        self.assertEqual(run()["transfer"], "PASS")
        cap["previous/direct"] = 1
        self.assertEqual(run()["readout"], "PASS")
        self.assertEqual(run()["transfer"], "HONEST NULL")
        cap["previous/direct"] = 0
        gains["unchanged"]["contrast"] = 0.
        self.assertEqual(run()["readout"], "HONEST NULL")
        self.assertEqual(run()["transfer"], "HONEST NULL")
        gains["unchanged"]["contrast"] = .01
        soft[LIVE]["families"].update(R1=-.1, R2=-.1)
        self.assertEqual(run()["readout"], "HONEST NULL")
        soft[LIVE]["families"]["R1"] = .2
        self.assertEqual(run()["transfer"], "PASS")
        cap[LIVE] = 1
        self.assertEqual(run()["readout"], "HONEST NULL")


if __name__ == "__main__":
    unittest.main()

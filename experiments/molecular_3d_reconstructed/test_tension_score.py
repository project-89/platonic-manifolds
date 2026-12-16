"""Synthetic checks of the tension split, readout bounds and separate verdicts."""

import json
import unittest

import numpy as np

from .tension_score import CONTROLS, GROUPS, PRIMARY, RAW, bounds, forecast, metrics, score


GROUP_IDS = [group for group in GROUPS for _ in range(4)]


class TensionTests(unittest.TestCase):
    def test_sealed_forecasts(self):
        y = np.arange(25.)/10
        t, tq = y - .25, np.linspace(-1., 1., 16)
        w = np.eye(25)[:16]
        p = forecast({"response/live": w}, y, t, tq)
        np.testing.assert_array_equal(p[RAW], y[:16])
        np.testing.assert_allclose(p[PRIMARY], tq+.25)
        np.testing.assert_allclose(p["mean/split"], tq+.25)
        self.assertEqual(p[RAW], forecast({"response/live": w}, y, t, tq+1)[RAW])
        json.dumps(p, allow_nan=False)
        w[0, :2] = [-.1, 1.1]
        with self.assertRaises(ValueError):
            forecast({"response/live": w}, y, t, tq)

    def test_deadband(self):
        row = metrics(np.array([-1e-4, 1e-4, -1., 1., -1.]),
                      np.array([-1., 1., -1e-4, 1e-4, 1.]))
        self.assertEqual((row["correct"], row["false_alarms"]), (0, 1))
        self.assertEqual((row["missed_negative"], row["missed_positive"]), (1, 2))
        self.assertEqual((row["unresolved"], row["predicted_unresolved"]), (2, 2))

    def test_independent_gates(self):
        truth = np.tile([-1., 1., 1., 1.], 4)
        pred = {k: np.zeros(16) for k in CONTROLS}
        pred.update({PRIMARY: truth.copy(), RAW: np.ones(16)})
        result = score(pred, truth, GROUP_IDS, 0)
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["split"], result["settling"]), ("PASS", "PASS"))
        self.assertEqual(result["overall"][RAW]["rmse"], 1.)
        self.assertEqual(result["groups"]["OCN"][PRIMARY]["detected"], 1)
        for key in ("split", "settling"):
            self.assertEqual(score(pred, truth, GROUP_IDS, 1)[key], "HONEST NULL")
        pred["response/direct/split"][:4] = truth[:4]+.0001
        result = score(pred, truth, GROUP_IDS, 0)
        self.assertEqual((result["split"], result["settling"]), ("PASS", "HONEST NULL"))
        pred[PRIMARY][1] = -.1  # New false alarm, despite more hits overall.
        self.assertEqual(score(pred, truth, GROUP_IDS, 0)["split"], "HONEST NULL")
        with self.assertRaises(ValueError):
            score(pred, truth, ["N3"]*16, 0)

    def test_concentration_exclusion(self):
        y, tq = np.ones(25), np.full(16, -2.)
        y[0] = -1.
        truth = np.tile([-1., 1., 1., 0.], 4)
        result = bounds(y, np.zeros(25), tq, truth, 10)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["raw"]["impossible"], [0, 4, 8, 12])
        self.assertEqual(result["split"]["impossible_positive"], 8)
        self.assertEqual(result["split"]["impossible_negative"], 0)
        self.assertAlmostEqual(result["raw"]["upper"][0], 1.)
        self.assertEqual(bounds(y, y, tq, truth, 1)["raw"]["impossible"], [])

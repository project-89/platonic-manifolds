"""Synthetic M3D-13 bounds, blocked splits, forecast changes and gates."""

import json
from unittest import TestCase

import numpy as np

from .spread_score import C, CONTROLS, LIBRARIES, PRIMARY, RAW, assess, interval


def example():
    y = np.tile([-1., 1., 1., 1.], 4)
    rows = {}
    for name in LIBRARIES:
        scale = 1. if name == "wide" else .5
        p = {key: np.zeros(16) for key in (*CONTROLS, RAW)}
        p[PRIMARY] = scale * y
        b = scale * np.repeat([-1., 1.], [10, 15])
        rows[name] = dict(pred=p, caps=0, interval=interval(b, p["tension"]))
    rows["wide"]["pred"]["substitute"] = .75 * y
    return rows, y


class SpreadScore(TestCase):
    def test_bounds_and_witnesses(self):
        tq = np.linspace(-.2, .3, 16)
        for b in (np.ones(25), np.arange(25.) / 25, np.repeat([0., 1.], [24, 1])):
            r = interval(b, tq)
            for key in ("lo", "hi"):
                w = np.asarray(r[key + "_witness"])
                self.assertAlmostEqual(w.sum(), 1.)
                self.assertGreaterEqual(w.min(), 0.)
                self.assertLessEqual(w @ w, C)
                self.assertAlmostEqual(w @ b, r[key + "_b"], places=10)
            np.testing.assert_allclose(r["lower"], tq + r["lo_b"], atol=2e-12)
            np.testing.assert_allclose(r["upper"], tq + r["hi_b"], atol=2e-12)
        # A lone nonzero label maximizes p subject to p² + (1-p)²/24 <= C.
        self.assertAlmostEqual(r["hi_b"], (1 + np.sqrt(24 * (25*C - 1))) / 25)
        self.assertEqual(r["lo_b"], 0.)

    def test_tied_range_and_decomposition(self):
        rows, y = example()
        result = assess(rows, y)
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["coverage"], result["settling"]), ("PASS", "PASS"))
        old = result["libraries"]["original"]
        self.assertAlmostEqual(old["floor"], .5)
        self.assertEqual(old["outside"], list(range(16)))
        self.assertEqual(old["impossible"], [])
        self.assertEqual(old["scales"]["90"][PRIMARY]["detected"], 4)
        self.assertEqual(old["groups"]["HCC"][PRIMARY]["detected"], 1)
        delta = result["change"]
        np.testing.assert_allclose(delta["replacement"], y * .25)
        np.testing.assert_allclose(delta["redistribution"], y * .25)
        np.testing.assert_allclose(delta["gain"], .25)
        np.testing.assert_allclose(delta["replacement_gain"], .1875)
        np.testing.assert_allclose(delta["redistribution_gain"], .0625)

    def test_separate_gates(self):
        rows, y = example()
        rows["original"]["interval"] = rows["wide"]["interval"]
        r = assess(rows, y)
        self.assertEqual((r["coverage"], r["settling"]), ("HONEST NULL", "PASS"))
        self.assertFalse(r["coverage_checks"]["floor"])
        rows, y = example()
        rows["wide"]["pred"]["response/fixed/split"][:4] = .9999 * y[:4]
        r = assess(rows, y)
        self.assertEqual((r["coverage"], r["settling"]), ("PASS", "HONEST NULL"))
        rows, y = example()
        rows["wide"]["pred"][PRIMARY][1] = -.1
        r = assess(rows, y)
        self.assertFalse(r["coverage_checks"]["false_alarms"])
        self.assertFalse(r["coverage_checks"]["group_signs"])
        self.assertFalse(r["coverage_checks"]["group_error"])
        self.assertEqual(r["coverage"], "HONEST NULL")
        rows, y = example()
        rows["stretched"]["caps"] = 1
        r = assess(rows, y)
        self.assertEqual((r["coverage"], r["settling"]), ("HONEST NULL", "HONEST NULL"))

    def test_scale_gate_and_sign_exclusion(self):
        rows, y = example()
        rows["wide"]["pred"][PRIMARY][::4] = -.5001
        r = assess(rows, y)
        self.assertTrue(r["coverage_checks"]["overall"])
        self.assertFalse(r["coverage_checks"]["compressed"])
        self.assertEqual(r["coverage"], "HONEST NULL")
        rows["original"]["interval"] = interval(np.ones(25), np.zeros(16))
        rows["original"]["pred"][PRIMARY] = np.ones(16)
        r = assess(rows, y)
        self.assertEqual(r["libraries"]["original"]["impossible"], [0, 4, 8, 12])
        with self.assertRaises(ValueError):
            assess(rows, y[:-1])

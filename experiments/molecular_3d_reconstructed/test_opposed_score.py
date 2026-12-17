"""Synthetic M3D-14 checks for paired force accounting and decisions."""

import json
from unittest import TestCase

import numpy as np

from .opposed_score import CONTROLS, LIBRARIES, PRIMARY, RAW, assess
from .spread_score import interval


def example():
    t = np.tile([.125, -.125, .25, -.25], 4)
    b = np.tile([-.5, .5, 1., -1.], 4)
    rows = {}
    for key in LIBRARIES:
        p = {k: t.copy() for k in (*CONTROLS, RAW)}
        p["zero"] = np.zeros(16)
        p[PRIMARY] = t+b if key == "opposed" else t+b/2
        rows[key] = dict(pred=p, interval=interval(np.repeat([-2., 2.], [12, 13]), t), caps=0)
    return rows, t+b


class OpposedScore(TestCase):
    def test_pair_order_tension_and_swap(self):
        rows, y = example()
        r = assess(rows, y)
        json.dumps(r, allow_nan=False)
        self.assertEqual((r["coverage"], r["settling"]), ("PASS", "PASS"))
        self.assertEqual(r["d"], [.5, -1.]*4)
        self.assertEqual(r["m"], [0.]*8)
        a, b = (r["libraries"][key] for key in LIBRARIES)
        self.assertEqual(b["pairs"]["tension"]["d"], [0.]*8)
        self.assertEqual(b["pairs"]["zero"]["d"], [.125, .25]*4)
        self.assertEqual(a["pairs"][PRIMARY]["swap_gain"], [.5, 2.]*4)
        self.assertEqual(b["pairs"][PRIMARY]["swap_d"]["correct"], 0)
        self.assertEqual(b["pairs"][PRIMARY]["swap_k"]["mse"], 2.5)
        self.assertEqual(b["pairs"][PRIMARY]["zero_d_k_rmse"], r["zero_d"]["rmse"])
        self.assertTrue(a["beats_zero_d"] and b["beats_zero_d"])
        self.assertEqual(a["overall"][PRIMARY]["d"]["mse"], .15625)
        self.assertEqual(a["magnitudes"]["0.10"][PRIMARY]["k"]["rmse"], .25)
        self.assertEqual(a["magnitudes"]["0.20"][PRIMARY]["d"]["rmse"], .5)
        self.assertEqual(a["displacements"]["+0.10"][PRIMARY]["positive"], 4)
        self.assertEqual(a["displacements"]["-0.20"][PRIMARY]["positive"], 4)

    def test_mean_and_half_difference(self):
        rows, y = example()
        rows["opposed"]["pred"][PRIMARY][:2] += [1., 0.]
        a = assess(rows, y)["libraries"]["opposed"]
        self.assertEqual(a["groups"]["FCN"][PRIMARY]["k"]["mse"], .25)
        self.assertEqual(a["groups"]["FCO"][PRIMARY]["k"]["mse"], 0.)
        self.assertEqual(a["overall"][PRIMARY]["m"]["mse"], .03125)
        self.assertEqual(a["overall"][PRIMARY]["d"]["mse"], .03125)
        self.assertEqual(a["overall"][PRIMARY]["d"]["correct"], 7)
        self.assertEqual(a["overall"][PRIMARY]["d"]["predicted_unresolved"], 1)
        checks = assess(rows, y)["coverage_checks"]
        self.assertTrue(checks["k"] and checks["d"])
        self.assertFalse(checks["group_error"] or checks["d_signs"] or checks["k_signs"])

    def test_settling_requires_direction_improvement(self):
        rows, y = example()
        p = rows["opposed"]["pred"]
        # An exact half-change and an incorrect average block the settling claim.
        p["response/matched/split"] = y+.125
        r = assess(rows, y)
        self.assertEqual((r["coverage"], r["settling"]), ("PASS", "HONEST NULL"))
        self.assertFalse(r["settling_checks"]["response/matched/split"])
        rows["together"]["caps"] = 1
        self.assertEqual(assess(rows, y)["coverage"], "HONEST NULL")

    def test_zero_direction_and_one_sided_truth(self):
        rows, y = example()
        p = rows["opposed"]["pred"]
        p[PRIMARY] = p["tension"].copy()
        r = assess(rows, y)
        self.assertFalse(r["coverage_checks"]["zero_d"])
        self.assertEqual(r["coverage"], "HONEST NULL")
        rows, y = example()
        y[2::4] = y[3::4] = 0.
        # B = -T on the second pair, yielding positive D on both pairs.
        r = assess(rows, y)
        self.assertEqual(r["zero_d"]["positive"], 8)
        self.assertEqual((r["coverage"], r["settling"]), ("HONEST NULL", "HONEST NULL"))

    def test_floor_and_input_checks(self):
        rows, y = example()
        a = rows["together"]
        a["interval"] = interval(np.zeros(25), a["pred"]["tension"])
        a["pred"][PRIMARY] = a["pred"]["tension"].copy()
        x = assess(rows, y)["libraries"]["together"]
        self.assertEqual(x["outside"], list(range(16)))
        self.assertEqual(x["impossible"], list(range(2))+[4, 5, 8, 9, 12, 13])
        self.assertAlmostEqual(x["floor"], np.sqrt(.625))
        with self.assertRaises(ValueError):
            assess(rows, y[:-1])
        a["pred"]["tension"][0] += 1.
        with self.assertRaises(ValueError):
            assess(rows, y)

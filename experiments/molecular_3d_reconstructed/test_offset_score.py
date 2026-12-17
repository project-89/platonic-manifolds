"""M3D-15 synthetic scores for paired changes and nominal correction gates."""

import json
from unittest import TestCase

import numpy as np

from .offset_score import LIBRARIES, MAPS, PRIMARY, UNCAL, assess


def example():
    b0 = np.array([.25, .5, .75, 1.])
    error = np.arange(1, 5)/8
    change = np.tile([-.5, .5, 1., -1.], 4)
    t = -b0.repeat(4)+change/4
    constant = t+b0.repeat(4)
    y = constant+change
    rows = {}
    for lib in LIBRARIES:
        p = dict(constant=constant.copy(), linear=constant+change/8)
        for key in MAPS:
            cal = y if key == "response/live" else constant
            p[key+"/cal"] = cal.copy()
            p[key+"/uncal"] = cal+error.repeat(4)
        for shift in (1, 2, 3):
            p[f"rotate{shift}"] = p[UNCAL]-np.roll(error, shift).repeat(4)
        rows[lib] = dict(t=t.copy(), b0=b0.copy(), pred=p, caps=0,
                         p0={key: b0+error for key in MAPS})
    return rows, y


class OffsetScore(TestCase):
    def test_anchored_reversal(self):
        rows, y = example()
        a = assess(rows, y)
        json.dumps(a, allow_nan=False)
        self.assertEqual(a["d"], [.5, -1.]*4)
        self.assertEqual(a["m"], [.25, .25, .5, .5, .75, .75, 1., 1.])
        self.assertEqual(a["change"], [-.5, .5, 1., -1.]*4)
        r = a["libraries"]["opposed"]
        self.assertEqual([r[k] for k in ("calibration", "prediction", "settling")], ["PASS"]*3)
        self.assertEqual(r["pairs"][UNCAL]["d"], r["pairs"][PRIMARY]["d"])
        self.assertEqual(r["pairs"][PRIMARY]["nominal_error"], [.125, .25, .375, .5])
        self.assertEqual(r["pairs"][PRIMARY]["gain"][:4], [.125**2]*4)
        self.assertEqual(r["groups"]["NNH"][UNCAL]["k"]["rmse"], .5)
        self.assertEqual(r["magnitudes"]["0.15"]["constant"]["d"]["rmse"], .5)
        self.assertEqual(r["magnitudes"]["0.25"]["constant"]["d"]["rmse"], 1.)
        self.assertEqual(r["overall"]["constant"]["change"]["correct"], 0)
        self.assertEqual(r["overall"]["constant"]["change"]["predicted_unresolved"], 16)

    def test_change_only_control(self):
        rows, y = example()
        p = rows["opposed"]["pred"]
        # An exact reversal with a wrong mean blocks settling's strict reversal gate.
        for suffix in ("cal", "uncal"):
            p["response/matched/"+suffix] = p["response/live/"+suffix]+.5
        r = assess(rows, y)["libraries"]["opposed"]
        self.assertEqual((r["calibration"], r["prediction"], r["settling"]),
                         ("PASS", "PASS", "HONEST NULL"))
        self.assertFalse(r["settling_checks"]["response/matched/cal"])
        p["linear"] = y+.5
        self.assertEqual(assess(rows, y)["libraries"]["opposed"]["prediction"], "HONEST NULL")

    def test_each_magnitude_and_group(self):
        rows, y = example()
        p = rows["opposed"]["pred"]
        for name in (PRIMARY, UNCAL):
            p[name].reshape(4, 4)[:, :2] -= .2
        c = assess(rows, y)["libraries"]["opposed"]["calibration_checks"]
        self.assertTrue(c["overall"])
        self.assertFalse(c["magnitudes"])
        rows, y = example()
        for name in (PRIMARY, UNCAL):
            rows["opposed"]["pred"][name][:4] -= .125
        c = assess(rows, y)["libraries"]["opposed"]["calibration_checks"]
        self.assertTrue(c["overall"] and c["magnitudes"])
        self.assertFalse(c["groups"])

    def test_caps_and_true_signs(self):
        rows, y = example()
        rows["together"]["caps"] = 1
        r = assess(rows, y)["libraries"]
        for k in ("calibration", "prediction", "settling"):
            self.assertEqual(r["together"][k], "HONEST NULL")
            self.assertEqual(r["opposed"][k], "PASS")
        y[2::4], y[3::4] = -1., 1.
        r = assess(rows, y)["libraries"]["opposed"]
        self.assertFalse(r["settling_checks"]["both_signs"])
        self.assertFalse(r["prediction_checks"]["both_signs"])

    def test_nominal_error_and_split_checks(self):
        rows, y = example()
        rows["opposed"]["p0"]["response/live"][0] += .125
        with self.assertRaises(ValueError):
            assess(rows, y)
        rows, y = example()
        rows["together"]["b0"][1] += .25
        with self.assertRaises(ValueError):
            assess(rows, y)
        with self.assertRaises(ValueError):
            assess({"opposed": rows["opposed"]}, y)

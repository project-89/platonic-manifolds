import unittest

from ..strength_time.quiet import flow
from .study import design, estimate, oracle, score


class ProbeTests(unittest.TestCase):
    def test_external_formula(self):
        y, z = .006, 2.
        h = y/float(flow(z))
        observed = estimate(y, z, .001)
        self.assertEqual(h, observed["value"])
        self.assertEqual(score(observed, h)["status"], "miss")
        self.assertEqual(score(estimate(y, z, .0001), h)["status"], "protected")
        self.assertEqual(score(estimate(-y, z, 0), -h)["relative"], 0.)

    def test_rate_bound(self):
        for z in (.6, 1.6, 2.5, 3.25):
            for y in (-.006, 0., .006):
                obs = estimate(y, z, .001)
                for i in range(-10, 11):
                    for sign in (-1, 1):
                        v = (y+sign*.001)/flow(z+i*.0001)
                        self.assertLessEqual(obs["outer"][0], v)
                        self.assertLessEqual(v, obs["outer"][1])

    def test_overlap(self):
        rows = [dict(id=0, y=0., z=0., h=2.), dict(id=1, y=.25, z=.25, h=3.)]
        boundary = oracle(rows, "h", .125, True)
        self.assertEqual(boundary["relative"], .2)
        self.assertEqual(boundary["absolute"], .5)
        rows[1]["z"] = .5
        self.assertTrue(oracle(rows, "h", .125, True)["feasible"])
        self.assertFalse(oracle(rows, "h", .125, False)["feasible"])
        rows[1]["h"] = -3.
        self.assertEqual(oracle(rows, "h", .125, False)["relative"], 1.)

    def test_design(self):
        data = design()
        self.assertEqual(len(data["sites"]), 1)
        self.assertEqual(data["patterns"].tolist()[-1], [0, 0])
        self.assertEqual(len(set(data["waits"])), 7)

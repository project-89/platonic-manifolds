import unittest

import numpy as np

from .study import box,fit,report_box,report_simplex,simplex


class Geometry(unittest.TestCase):
    def test_fixed_origin(self):
        x = np.array([[1.,0.],[0.,1.],[1.,1.]])
        q = np.array([[0.,1.],[-1.,0.]])
        a,b,c = fit(x,3*x@q)
        for actual,expected in zip((a,b,c),(q,3*q,3*q)):
            np.testing.assert_allclose(actual,expected,atol=1e-12)
        with self.assertRaises(ValueError):
            fit(x[:1],x[:1])

    def test_shear(self):
        inputs = box(2,4,7)
        table = report_box(**inputs)
        self.assertLess(table["rotated"]["fits"]["orthogonal"]["worst"],1e-12)
        for row in table.values():
            self.assertLess(row["closure"],1e-12)
            self.assertLess(row["fits"]["linear"]["worst"],1e-12)
        self.assertGreater(table["sheared"]["fits"]["similarity"]["worst"],.01)
        inputs["anchors"][0] = inputs["held"][0]
        with self.assertRaises(ValueError):
            report_box(**inputs)

    def test_simplex(self):
        sample = np.random.default_rng(31).normal(size=(7,6))
        full = report_simplex(simplex(sample,7,6))
        self.assertLess(full["worst"],1e-12)
        self.assertEqual(full["lower_bound"],0.)
        few = report_simplex(simplex(sample,7,2))
        self.assertGreaterEqual(few["rms_squared_error"],few["lower_bound"])
        self.assertGreater(few["lower_bound"],0.)
        with self.assertRaises(ValueError):
            simplex(sample,7,7)

    def test_sharp_bound(self):
        # Centered square, normalized to unit mean squared separation.
        points = np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])*np.sqrt(3/8)
        summary = report_simplex(points)
        self.assertAlmostEqual(summary["rms_squared_error"],summary["lower_bound"])

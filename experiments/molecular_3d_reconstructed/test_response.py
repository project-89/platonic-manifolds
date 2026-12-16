"""Independent small force laws and symmetry checks. No electronic measurements."""

import unittest

import numpy as np

from .response_force import axial, cases, transverse, nuclear_force, PAIRS
from .response_observations import audit_log, ROT, slope, stress, withheld


class InstrumentTests(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[-2., 0., 0.], [0., 0., 0.], [3., 0., 0.]])
        self.m = np.array([1., 6., 7.])

    def test_design(self):
        rows = cases()
        self.assertEqual(len({x["geometry"] for x in rows}), 25)
        self.assertEqual(len({x["composition"] for x in rows}), 4)
        h = [x for x in rows if x["group"] == "HCN"]
        self.assertEqual(len(h), 10)
        self.assertEqual(len({x["composition"] for x in h}), 1)

    def test_directions(self):
        v = transverse(self.m, ROT[1])
        xyz = self.xyz @ ROT
        np.testing.assert_allclose(self.m @ v, 0., atol=1e-15)
        np.testing.assert_allclose(v[1]-v[2], ROT[1])
        for i, j in PAIRS:
            u = axial(xyz, self.m, i, j)
            np.testing.assert_allclose(self.m @ u, 0., atol=1e-15)
            self.assertAlmostEqual(np.sum(u*v), 0.)
            new = xyz + .001*u
            self.assertAlmostEqual(np.linalg.norm(new[i]-new[j])-np.linalg.norm(xyz[i]-xyz[j]), .001)
        with self.assertRaises(ValueError):
            axial(self.xyz, self.m, 0, 0)

    def test_coulomb_and_tension(self):
        z = np.array([1., 1., 1.])
        f = nuclear_force(self.xyz, z)
        self.assertAlmostEqual(f[0, 0], -.25-.04)
        np.testing.assert_allclose(f.sum(0), 0., atol=1e-15)
        tension = np.array([[.2, 0, 0], [.1, 0, 0], [-.3, 0, 0]])
        self.assertAlmostEqual(stress(dict(xyz=self.xyz, force=tension)), .2)

    def test_side_force_sign_and_resolution(self):
        # Signed transverse harmonic potential in a symmetric frame.
        u = transverse(self.m, [0., 1., 0.])
        xyz = self.xyz.copy()
        xyz[2, 0] = 2.
        for k in (-.2, 0., .7):
            def sample(q):
                f = np.zeros_like(xyz)
                f[:, 1] = k*q*np.array([.5, -1., .5])
                return dict(xyz=(xyz+q*u).tolist(), force=f.tolist(), E=k*q*q/2)

            def pair(h):
                return dict(h=h, u=u.tolist(), points=[sample(-h), sample(h)])

            row = dict(center=sample(0.), side=[pair(.004), pair(.002)],
                       cold=dict(h=.003, points=[sample(-.003), sample(0.), sample(.003)]))
            np.testing.assert_allclose(withheld(row, audit_log()), [k, k], atol=1e-14)
            row["cold"]["points"][1]["E"] += .001
            with self.assertRaises(ValueError):
                withheld(row, audit_log())
            row["side"][0]["points"][1]["E"] += .001
            with self.assertRaises(ValueError):
                slope(row["center"], row["side"], audit_log())

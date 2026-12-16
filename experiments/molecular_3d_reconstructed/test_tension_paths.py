"""M3D-12 synthetic checks. No electronic solver is called."""

import json
from types import SimpleNamespace
import unittest

import numpy as np

from .response_force import LARGE, SMALL
from .tension_paths import axial_mode, axial_value, fixed, fixed_value


class TensionPaths(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[-2., 0., 0.], [0., 0., 0.], [3., 0., 0.]])
        self.case = dict(id="fixture", xyz=self.xyz.tolist(), charge=1, Z=[1, 2, 4])

    def test_cold_samples_and_fixed_lengths(self):
        def fake_scf(lib, x, z, basis, **kw):
            self.assertEqual(kw, dict(charge=1, mult=1, uhf=False, tol=1e-10,
                                      need_grad=False, init_P=None))
            self.assertEqual(basis, LARGE)
            q = x[1, 1]-x[0, 1]
            np.testing.assert_allclose(np.linalg.norm(np.diff(x, axis=0), axis=1), [2., 3.])
            np.testing.assert_allclose(np.array([1, 2, 4]) @ (x-self.xyz), 0., atol=1e-14)
            e = -.35*q*q
            return dict(E=e, E_elec=e, E_nuc=0., converged=True, S2=0., err=0., iters=1, n_a=3, n_b=3)

        lp = SimpleNamespace(ATOMIC_MASSES={1: 1., 2: 2., 4: 4.}, solve_scf=fake_scf,
                             build_basis=lambda lib, data, z, basis: basis)
        inst = SimpleNamespace(lp=lp, lib=None, data=None, calls=0)
        raw = json.loads(json.dumps(fixed(inst, self.case), allow_nan=False))
        self.assertEqual(inst.calls, 5)
        center = dict(xyz=self.xyz.tolist(), E=0.)
        self.assertAlmostEqual(fixed_value(raw, center)["b"], -.7)
        with self.assertRaises(ValueError):
            fixed_value(raw, dict(center, E=1.))
        raw["points"][1]["E"] += .001
        with self.assertRaises(ValueError):
            fixed_value(raw, center)

    def test_axial_slope(self):
        def sample(x):
            q = x[1, 0]-x[0, 0]-2
            return dict(xyz=x.tolist(), force=[[2*q, 0., 0.], [-2*q, 0., 0.], [0., 0., 0.]], E=q*q)

        def probe(u, h):
            np.testing.assert_allclose(u[1]-u[0], [1., 0., 0.])
            np.testing.assert_allclose(u[0], u[2])
            return dict(h=h, u=u.tolist(), points=[sample(self.xyz+s*h*u) for s in (-1, 1)])

        def center(case, basis):
            self.assertEqual(basis, SMALL)
            return dict(masses=[1., 2., 4.], basis=basis, center=sample(self.xyz)), probe

        row = axial_mode(SimpleNamespace(center=center), self.case)
        self.assertAlmostEqual(axial_value(row, sample(self.xyz)), 2.)
        with self.assertRaises(ValueError):
            axial_value(row, dict(sample(self.xyz), E=1.))

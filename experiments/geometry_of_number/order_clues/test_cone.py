import unittest

import numpy as np
from scipy.optimize import linprog

from .cone import polytope


class ConeTests(unittest.TestCase):
    def compare(self, values, expected):
        self.assertEqual(values.shape[1], len(expected))
        for row in expected:
            self.assertLess(np.max(np.abs(values.T - row), axis=1).min(), 1e-8)

    def test_symmetric_simplex(self):
        z = np.eye(3)
        self.compare(polytope(z, []), 3*z)
        self.compare(polytope(z, [[0,1],[1,2],[0,2],[0,1]]),
                     [[0,0,3],[0,1.5,1.5],[1,1,1]])

    def test_two_generators(self):
        # One constraint: third symbol is the product of the first two.
        z, _ = np.linalg.qr(np.array([[1.,0.],[0.,1.],[1.,1.]]))
        self.compare(polytope(z, [[0,1]]), [[0,1.5,1.5],[.75,.75,1.5]])
        self.compare(polytope(z, [[1,0]]), [[1.5,0,1.5],[.75,.75,1.5]])
        self.compare(polytope(np.array([[1.],[2.]]), [[0,1]]), [[2/3,4/3]])

    def test_reject_incompatible_strict_order(self):
        with self.assertRaises(ValueError):
            polytope(np.eye(4), [[0,1],[1,0]])

    def test_independent_contrast_bounds(self):
        rng = np.random.default_rng(912)
        # Synthetic mixtures with repeated constraints and many parallel planes.
        x = np.vstack([np.eye(5),rng.integers(1,5,size=(29,5))])
        z, _ = np.linalg.qr(x)
        labels = x @ rng.uniform(.1,2,5)
        clues = np.array([rng.choice(len(x),2,replace=False) for _ in range(40)])
        low,high = np.take_along_axis(clues,labels[clues].argsort(1),1).T
        vertices = polytope(z,np.c_[low,high])
        self.compare(polytope(z @ np.linalg.qr(rng.normal(size=(5,5)))[0],
                              np.c_[low,high][::-1]), vertices.T)
        for contrast in rng.normal(size=(20,5)):
            sol = linprog(contrast, A_ub=x[low]-x[high], b_ub=np.zeros(len(low)),
                          A_eq=x.mean(0,keepdims=True), b_eq=[1.])
            self.assertTrue(sol.success)
            self.assertAlmostEqual((contrast @ vertices[:5]).min(),sol.fun,places=8)

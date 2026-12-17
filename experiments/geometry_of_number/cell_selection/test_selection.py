"""Local unit tests on small graphs and analytic fixtures. No random 600-cell settlement."""
import unittest

import numpy as np
from scipy.special import ive
from . import flow as f, study as s


class TestSelection(unittest.TestCase):
    def test_bessel(self):
        k = np.geomspace(1e-9,6,100)
        np.testing.assert_allclose(f.response(k),ive(2,2*k)/ive(1,2*k),rtol=2e-11)

    def test_design(self):
        d = s.inputs()
        self.assertTrue(np.all(d["swaps"].sum(1)==12))
        self.assertFalse(d["swaps"].diagonal().any())
        self.assertLess((d['swaps']*d['cell']).sum()/1440,.25)
        self.assertEqual(np.linalg.matrix_rank(12*np.eye(120)-d["swaps"]),119)
        w = s.frame(d["order"])
        t = d["cell"]/6
        for j in [0,4]:
            a = s.scores(t,w,w[:,j:j+4])
            self.assertAlmostEqual(a["smooth" if j==0 else "opposite"],1.)
            self.assertLess(a["clock_error"],1e-11)
        a = s.scores(t,w,np.ones((120,4)))
        self.assertAlmostEqual(a["clock_error"],10.)
        self.assertAlmostEqual(a["target"],0.)
        x = np.tile(np.eye(8).reshape(2,8,4), (8,1,1))
        # Repeated training and test vectors spanning the same space.
        y = w @ x
        self.assertAlmostEqual(s.readout(t,w,y)["min_fraction"],.125)
        self.assertAlmostEqual(s.readout(t,w,y)["fitted_overlap"],1.)

        for collapsed in (np.ones_like(y),np.repeat(w[None,:,:4],16,axis=0)):
            result = s.readout(t,w,collapsed)
            self.assertLess(result["fit_rank"],8)
            self.assertIsNone(result["fitted_overlap"])

    def test_gradient(self):
        rng = np.random.default_rng(7541)
        a = np.ones((7,7))-np.eye(7)
        q = f.unit(rng.standard_normal((2,7,4)))
        for arm in f.ARMS:
            k = rng.uniform(.15,2,(2,21 if arm=="live" else 1))
            for mode in f.MODES:
                rhs,capital = f.vector_field(a,arm,mode,2)
                x,y = rhs(q,k)
                np.testing.assert_allclose((x*q).sum(2),0,atol=1e-14)
                h = 1e-5
                diff = (capital(f.unit(q+h*x),k+h*y)-capital(f.unit(q-h*x),k-h*y))/(2*h)
                expected = 6*s.energy(x)+(21 if arm=="shared" else 1)*(y*y/f.response(k)).sum(1)
                np.testing.assert_allclose(diff,expected,rtol=2e-8,atol=1e-8)

    def test_relabelling(self):
        rng = np.random.default_rng(6200)
        a = np.zeros((9,9))
        for i in range(9):
            a[i,(i+1)%9] = a[(i+1)%9,i] = 1
        q = f.unit(rng.normal(size=(2,9,4)))
        p = rng.permutation(9)
        for arm in f.ARMS:
            def solution(a,q):
                return f.simulate(a,q,arm,"balanced",times=(0,1))["x"][-1]
            np.testing.assert_allclose(solution(a,q)[:,p],solution(a[np.ix_(p,p)],q[:,p]),atol=1e-12)

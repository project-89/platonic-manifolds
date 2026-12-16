"""Development only. Four sites with no assessment schedules or identifiers."""
import unittest

import numpy as np

from ..living import flow
from . import study as d


class QuaternionTest(unittest.TestCase):
    def setUp(self):
        ids = np.arange(4)
        self.L = d.layout(ids[:, None]^ids)
        rng = np.random.default_rng(51)
        self.q = d.unit(rng.normal(size=(2,4,4)))
        self.k = rng.uniform(.7,1.3,(2,16))

    def test_gradient(self):
        for cross in (0, 1):
            u, v, _ = d.rhs(self.L, self.q, self.k, cross=cross)
            self.assertLess(d.peak(d.dot(self.q,u)), 1e-12)
            def energy(h):
                return d.capital(self.L, d.unit(self.q+h*u), self.k+h*v, cross)
            rate = (u*u).sum(axis=(1,2)) + (v*v/flow._ratio(self.k)).sum(axis=1)
            np.testing.assert_allclose((energy(1e-6)-energy(-1e-6))/2e-6, rate, atol=1e-7, rtol=0.)

    def test_scalar(self):
        x = np.array([[0., .51, .08, .4], [.4, .2, .77, -.5]])
        q = d.initial(2,4)
        q[:,:,0] = np.cos(x)
        q[:,:,1] = np.sin(x)
        dx, dk = flow.rhs(self.L[2], x, self.k, 1., d.R)
        u, v, _ = d.rhs(self.L, q, self.k)
        np.testing.assert_allclose(dx, u[:,:,1]*q[:,:,0]-u[:,:,0]*q[:,:,1], atol=1e-13)
        np.testing.assert_allclose(dk, v, atol=1e-13)
        q, k = d.evolve(self.L, q, self.k, .13, refine=4)
        w = self.k
        for _ in range(52):
            x,w,_ = flow.step(self.L[2], x, w, .13/52, 1., d.R)
        np.testing.assert_allclose(x, np.arctan2(q[:,:,1],q[:,:,0]), atol=1e-7, rtol=0.)
        np.testing.assert_allclose(k, w, atol=1e-7, rtol=0.)

    def test_step_refinement(self):
        q, k = d.evolve(self.L, self.q, self.k, .24)
        q2, k2 = d.evolve(self.L, self.q, self.k, .24, refine=2)
        self.assertLess(d.peak(q-q2), 5e-6)
        self.assertLess(d.peak(k-k2), 1e-6)

    def test_mirror(self):
        sites = np.array([[2,3,1],[2,3,1]])
        x = d.write(self.L, sites, np.array([1,-1]), .27, "live")
        np.testing.assert_allclose(x["F"][:,0],x["F"][:,1], atol=1e-10, rtol=0.)
        np.testing.assert_allclose(x["q"][:,0]*[1,1,1,-1],x["q"][:,1], atol=1e-10, rtol=0.)
        np.testing.assert_allclose(x["k"][:,0].reshape(-1,4,4).transpose(0,2,1),
                                   x["k"][:,1].reshape(-1,4,4), atol=1e-10, rtol=0.)
        self.assertGreater(d.peak(x["k"][-1,0]-x["k"][-1,1]),1e-5)

    def test_instrument(self):
        sites = np.array([[1,2,3],[1,2,3]])
        k = np.ones((2,16))
        k[0,6] = k[1,9] = 1.1
        v = d.measure(self.L, sites[:,:2], k)[0]
        pred, site, margin = d.decode(v, sites[:,:2])
        np.testing.assert_array_equal(pred, [1,-1])
        np.testing.assert_array_equal(site,[3,3])
        np.testing.assert_allclose(margin,.1,atol=1e-12)

if __name__ == "__main__":
    unittest.main()

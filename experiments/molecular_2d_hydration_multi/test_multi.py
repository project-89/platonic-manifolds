import unittest

import numpy as np

from . import measure as m, report as r
from .panel import possible, band


class Multi(unittest.TestCase):
    def test_fixed_band_and_intervals(self):
        def row(g,t):
            return dict(mp=t,dg=g,low=g,high=g,bands=band(g,t))
        a = row(-4,-60)
        self.assertEqual(a["bands"],[1,1])
        self.assertTrue(possible(a,row(-3.5,2),"melting"))
        self.assertFalse(possible(a,row(-4.1,2),"melting"))
        self.assertFalse(possible(a,dict(row(-3.5,2),high=-3.4),"melting"))
        self.assertTrue(possible(a,row(-2,-53),"hydration"))
        self.assertFalse(possible(a,row(-2,-52),"hydration"))

    def test_joint_polar_and_zero_target(self):
        y = np.array([[0.,0.],[1.,0.],[0.,1.]])
        ix = np.array([[1,0],[2,0],[2,0],[1,0]])
        x = m.contrast(y,ix)[None]
        swaps = np.array([[1.,1.],[-1.,1.]])
        full = m.transfer(x,[y]*6,ix,swaps)
        np.testing.assert_allclose(full["margins"][0],[[1,1],[1,-1]])
        one = m.transfer(x,[y[:,:1]]*6,ix,swaps)
        np.testing.assert_allclose(one["margins"][0],[[0,1],[0,-1]])

    def test_conditional_kernel(self):
        h = np.repeat([0,1],6)
        x = np.random.default_rng(4).normal(size=(12,5))
        g = m.blocks(x,h)
        np.testing.assert_array_equal(m.blocks(h[:,None].astype(float),h),0)
        np.testing.assert_allclose(g.sum(1),0,atol=1e-12)
        np.testing.assert_array_equal(g[:6,6:],0)
        self.assertAlmostEqual(np.linalg.norm(g),1.)
        np.testing.assert_allclose(g,m.blocks(x+h[:,None]*3,h),atol=1e-12)

    def test_projection_and_swaps(self):
        h = np.repeat(np.arange(3),6)
        b = np.tile([0,1,2,0,1,2],3)
        words = {k:np.tile(np.eye(9),(6,1,1)) for k in m.ARMS}
        words["ordinal"] = np.tile(np.arange(9.)[:,None],(6,1,1))
        data = {s:np.eye(3)[b] for s in m.SOURCES}
        g = m.geometry(data,words,np.c_[h,b],np.arange(18).reshape(-1,2),0,np.random.default_rng(1))
        np.testing.assert_allclose(g["cka"][:,0,0,0],1.)
        np.testing.assert_allclose(g["cka"][:,1],0,atol=1e-12)
        self.assertLess(g["cka"][0,0,1:,0].mean(),.5)

    def test_paired_gate(self):
        self.assertFalse(r.describe(np.zeros(1000))["passed"])
        v = np.r_[1.,np.zeros(999)]
        self.assertEqual(r.describe(v)["tail"],.001)
        self.assertTrue(r.describe(v)["passed"])
        self.assertFalse(r.describe(v-v)["passed"])

    def test_input_separation(self):
        body,_,words = m.inputs()
        self.assertEqual(len(m.reversals(body)),6)
        for k,axis in zip(m.TASKS,(0,1)):
            a,b = np.array(body["pairs"][k]).T
            bands = np.array([v["bands"] for v in body["rows"]])
            np.testing.assert_array_equal(bands[a,axis],bands[b,axis])
            self.assertTrue(np.all(bands[a,1-axis]!=bands[b,1-axis]))
        self.assertEqual(words["atlas"].shape,(6,9,1024))
        self.assertEqual(words["qwen"].shape,(6,9,3584))


if __name__=="__main__":
    unittest.main()

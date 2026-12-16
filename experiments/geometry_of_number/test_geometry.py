import unittest
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import i0
from . import measure as m, report, setup


class NumberTests(unittest.TestCase):
    def test_inputs(self):
        table,data = setup.inputs(setup.OUT/"inputs")
        r,t = m.validate(table,data["lengths"])
        self.assertEqual(r.shape,(66,6))
        self.assertEqual(t.shape,(160,2,3))
        self.assertEqual(len(list(m.count_matrices(data))),8)
        np.testing.assert_array_equal(setup.trips(),t+100)
        self.assertEqual(setup.render(321),("321"," 321"," three hundred twenty one",
             " 3 2 1"," 321.00"," 594.15"," 609.80"," -321.00"))

    def test_contrast_cancels(self):
        table,data = setup.inputs(setup.OUT/"inputs")
        r,t = m.validate(table,data["lengths"])
        rng = np.random.default_rng(1)
        f,g = rng.normal(size=(2,900))
        n = np.arange(900)
        kernel = f[:,None]+f+g[abs(n[:,None]-n)]
        edges,_ = m.evaluate(kernel,r,t)
        np.testing.assert_allclose(edges[:,::2].mean(1),edges[:,1::2].mean(1),atol=1e-14)
        oracle = np.gcd(n[:,None]+100,n+100)>1
        edges,_ = m.evaluate(oracle.astype(float),r,t)
        np.testing.assert_array_equal(edges[:,::2],1.)
        np.testing.assert_array_equal(edges[:,1::2],0.)

    def test_order(self):
        v = np.arange(900)
        t = setup.trips()-100
        for x in (v,v*1.8+32,273.15+v,-v):
            _,margins = m.evaluate(-abs(x[:,None]-x),np.array([[0]*6]),t)
            self.assertTrue((margins>0).all())
        _,margins = m.evaluate(((v[:,None]//100)==v//100).astype(float),np.array([[0]*6]),t)
        np.testing.assert_array_equal(margins[:,0],-1.)
        np.testing.assert_array_equal(margins[:,1],0.)

    def test_dynamics(self):
        z = m.unit(np.random.default_rng(7).normal(size=(80,16)))
        (live,fixed,shuffled),trace = m.star(z,6)
        w = trace["weights"]
        bath = z[trace["neighbors"]]
        np.testing.assert_allclose(live,m.unit(np.einsum("ij,ijk->ik",np.log(i0(w)),bath)),atol=1e-13)
        np.testing.assert_allclose(fixed,m.unit(bath.sum(1)),atol=1e-13)
        self.assertGreater(np.linalg.norm(live-shuffled),0.)
        self.assertTrue((trace["neighbors"]!=np.arange(len(z))[:,None]).all())
        self.assertGreater(np.diff(trace["capital"],axis=0).min(),-1e-12)

    def test_summary(self):
        edges = np.zeros((13,66,6))
        edges[0,:,::2] = .5
        edges[1,:,::2] = .75
        edges[5,:,::2] = 1.
        r = report.factor_report(edges)["primary"]
        self.assertEqual(r["direct"]["wins"],50)
        self.assertEqual(r["direct_over_permuted"]["mean"],.375)
        self.assertEqual(r["live_over_direct"]["mean"],.25)
        self.assertEqual(r["frozen"]["ties"],50)
        self.assertFalse(r["frozen"]["passed"])

    def test_nuisance(self):
        table,data = setup.inputs(setup.OUT/"inputs")
        r,_ = m.validate(table,data["lengths"])
        counts = csr_matrix(np.eye(900))
        a,b,x,y,_ = m.nuisance(data,0,counts,r)
        self.assertEqual(y.shape,(396,16))
        self.assertEqual(x.shape,(504*503//2,16))
        self.assertFalse(np.isin(np.r_[a,b],r).any())


if __name__=="__main__":
    unittest.main()

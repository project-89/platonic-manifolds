import unittest
import numpy as np
from scipy.sparse import csr_matrix

from .geometry import (draws, fit, half, holm, isometry_gate, normalized,
                       nuisances, paired, residual, span, ucenter)
from .study import dictionaries, pool
from .prepare import norm


class SubspaceTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)
        self.x = self.rng.standard_normal((80,16))
        self.q = self.rng.standard_normal((40,16))
        self.r = np.linalg.qr(self.rng.standard_normal((16,16)))[0]

    def test_true_rotation(self):
        x,q,r = self.x,self.q,self.r
        p = fit(x,x@r+3,q,q,q@r+3,16)
        a = paired(p["x"],p["y"],p["ex"],p["ey"])
        self.assertTrue(isometry_gate(a))
        self.assertLess(a["distortion"],1e-12)
        self.assertAlmostEqual(a["energy_x"],1.)
        self.assertAlmostEqual(a["energy_y"],1.)

    def test_no_query_leakage(self):
        x,q,r = self.x,self.q,self.r
        a = fit(x,x@r,q,q,q@r,12)
        b = fit(x,x@r,q[:2],q[:2],(q@r)[:2],12)
        for key in ("x","static","y","ex","ey"):
            np.testing.assert_allclose(a[key][:2],b[key],atol=1e-12)
        c = fit(x,x@r,q,q,(q@r)[::-1],12)
        np.testing.assert_allclose(a["x"],c["x"])

    def test_sparse_counts(self):
        x,q = self.x,self.q
        y = self.rng.random((120,2050))
        y[y<.95]=0
        a = fit(x,y[:80],q,q,y[80:],12)
        b = fit(x,csr_matrix(y[:80]),q,q,csr_matrix(y[80:]),12)
        u,v = paired(a["x"],a["y"],a["ex"],a["ey"]),paired(b["x"],b["y"],b["ex"],b["ey"])
        for key in u:
            self.assertAlmostEqual(u[key],v[key],places=10)
        np.testing.assert_allclose(b["ey"],np.sum((y[80:]-y[:80].mean(0))**2,axis=1))

    def test_distortion_and_bound(self):
        x,y = self.x,self.x[::-1]
        a = paired(x,y,(x*x).sum(1),(y*y).sum(1))
        self.assertFalse(isometry_gate(a))
        self.assertLessEqual(a["rms_floor"],a["row_rms"])
        self.assertAlmostEqual(a["row_rms"]**2,2-2*a["cosine"])
        # Angles alone cannot certify this particular map.
        b = paired(x,-x,(x*x).sum(1),(x*x).sum(1))
        self.assertAlmostEqual(b["cka"],1.)
        self.assertFalse(isometry_gate(b))

    def test_center_and_partial(self):
        g = self.x@self.x.T
        np.testing.assert_allclose(ucenter(g).sum(0),0.,atol=1e-12)
        n = 80
        words = ["The molecule is a natural product found in species "+str(i) for i in range(n)]
        c = self.rng.normal(size=(n,30))
        c /= np.linalg.norm(c,axis=1)[:,None]
        basis = span(nuisances(csr_matrix(c),words,np.ones(n)))
        v = normalized(c@c.T)
        self.assertLess(np.linalg.norm(residual(v,basis)),1e-12)
        u = normalized(g)
        self.assertAlmostEqual(u@residual(v,basis),residual(u,basis)@v)
        self.assertEqual(norm("The molecule is A. The molecule is A."),"the molecule is a.")

    def test_random_codes_stable_by_id(self):
        atlas = self.rng.standard_normal((600,12))
        p = self.rng.random(600)
        first = dictionaries(np.arange(600),p,atlas)
        ids = np.arange(12,579,4)
        for (k,a),(label,b) in zip(first,dictionaries(ids,p,atlas)):
            self.assertEqual(k,label)
            if a is not None:
                np.testing.assert_array_equal(a[ids],b)
                np.testing.assert_allclose(np.linalg.norm(a,axis=1),1.)
        self.assertIsInstance(pool(csr_matrix(self.q),None),csr_matrix)

    def test_permutation_and_holm(self):
        g = self.q@self.q.T
        groups = np.arange(len(g))%3
        seed = 417
        v = half(g)
        null = draws(v,v[:,None],groups,seed,3)
        rng = np.random.default_rng(seed)
        for a in null:
            idx = np.arange(len(g))
            for z in range(3):
                m = np.flatnonzero(groups==z)
                idx[m] = rng.permutation(m)
            self.assertAlmostEqual(a[0],half(g[idx][:,idx])@v)
        np.testing.assert_allclose(holm([.02,.01,.005,.3]),[.04,.03,.02,.3])


if __name__=="__main__":
    unittest.main()

import unittest

import numpy as np

from .measure import affine, perpendicular, quadratic, i, M, charts
from .report import paired, samples, improves, transfer
from .panel import panel, prior, flatten, possible


class ResidualTest(unittest.TestCase):
    def test_projection_and_holdout(self):
        rng = np.random.default_rng(89)
        d = rng.normal(size=(32,3))
        d = np.column_stack((d,d[:,0]+d[:,2]))
        y = rng.normal(size=(32,12))
        r,fit,x,left,meta = affine(d,y,24)
        self.assertEqual(meta["rank"],4)
        np.testing.assert_allclose(x[:24].T@r[:24],0,atol=1e-12)
        np.testing.assert_allclose(fit+r,y,atol=1e-12)
        b = rng.normal(size=(5,12))
        shifted = affine(d,y+x@b,24)[0]
        np.testing.assert_allclose(shifted,r,atol=1e-12)
        other = y.copy()
        other[24:] += 100
        np.testing.assert_allclose(affine(d,other,24)[1],fit)
        drift = y.copy()
        drift[24:] += x[24:]@b
        np.testing.assert_allclose(affine(d,drift,24)[0][24:]-r[24:],x[24:]@b,atol=1e-12)
        extra,penalty = quadratic(r,x,left,24)
        self.assertGreater(penalty,0)
        np.testing.assert_allclose(x[:24].T@extra[:24],0,atol=1e-12)

    def test_feature_space(self):
        rng = np.random.default_rng(13)
        y = rng.normal(size=(29,17))
        d = rng.normal(size=(29,5))
        _,_,x,left,_ = affine(d,y,20)
        coef = left@y[:20]
        z,basis = perpendicular(y,coef,20)
        np.testing.assert_allclose(z@basis.T,0,atol=1e-12)
        np.testing.assert_allclose(x[:20].T@z[:20],0,atol=1e-12)
        np.testing.assert_allclose(perpendicular(y+x@coef,coef,20)[0],z,atol=1e-12)
        self.assertTrue(np.all(np.linalg.norm(np.diff(z,axis=0),axis=1)<=
                               np.linalg.norm(np.diff(y,axis=0),axis=1)+1e-12))

    def test_no_test_fitting(self):
        rng = np.random.default_rng(331)
        v = {k:rng.normal(size=(112,64)) for k in ("live","fixed")}
        d = rng.normal(size=(112,14))
        v["descriptors"] = np.column_stack((d,d[:,0]+d[:,1]))
        a,_,_ = charts(v,8)
        for x in v.values():
            x[M+4:] *= 20
        b,_,_ = charts(v,8)
        for arm in a:
            np.testing.assert_allclose(a[arm][:i.N+2],b[arm][:i.N+2],atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(a["joint"],axis=1),1)

    def test_samples(self):
        g,v = panel(),prior.panel()
        rows = flatten(g)
        self.assertTrue(all(possible(a,b) for a,b in zip(rows[::2],rows[1::2])))
        self.assertTrue({r["ik14"] for r in rows}.isdisjoint(r["ik14"] for r in flatten(v)))
        sets = {k:(ix,w) for k,ix,w in samples(g,v)}
        ix,w = sets["fresh"]
        self.assertEqual(len(ix),39)
        self.assertAlmostEqual(w[ix<21].sum(),.5)
        self.assertEqual(len(sets["reverse"][0]),16)
        self.assertEqual(len(sets["same_size"][0]),5)
        self.assertEqual(len(sets["distant"][0]),14)
        for name in ("direct","previous","previous_direct"):
            self.assertTrue(set(ix).isdisjoint(sets[name][0]))

    def test_paired_changes(self):
        a = np.array([[1,1,-1],[1,0,-1],[0,1,-1.]])
        b = np.array([[-1,1,1],[1,0,-1],[0,0,-1.]])
        change = paired((a,),(b,),np.arange(3),np.array([.5,.25,.25]))
        self.assertEqual(change["margin"],.5)
        self.assertAlmostEqual(change["tail"],1/3)
        self.assertEqual(change["accuracy"],.25)
        self.assertEqual(change["improved"],1)
        self.assertEqual(change["worsened"],1)
        self.assertFalse(improves(change))
        self.assertFalse(transfer(dict(gain=.01,tail=.05,accuracy=.5)))


if __name__=="__main__":
    unittest.main()

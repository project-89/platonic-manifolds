import unittest

import numpy as np
from scipy.sparse import csr_matrix

from experiments.molecular_2d_subspace.geometry import nuisances, ucenter, half
from .geometry import center, contrast, Target, gains, Basis
from .prepare import matching


class Replication(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(191)
        self.x=self.rng.normal(size=(48,23))

    def test_match(self):
        # Taking the closest edge first would strand the two outer molecules.
        a=np.zeros((4,6))
        a[:,1]=[10,14,15,19]
        np.testing.assert_array_equal(matching(a),[[0,1],[2,3]])
        a[0,2]=1
        np.testing.assert_array_equal(matching(a),[[1,2]])

    def test_blind_deflation(self):
        ids=np.arange(25)
        y,u=center(self.x,ids,True)
        changed=self.x.copy()
        changed[25:]+=100
        z,v=center(changed,ids,True)
        np.testing.assert_allclose(y[:25],z[:25])
        np.testing.assert_allclose(u,v)
        np.testing.assert_allclose(y@u,0,atol=1e-12)
        x=self.x-self.x[ids].mean(0)
        np.testing.assert_allclose(y@y.T,x@x.T-np.outer(x@u,x@u),atol=1e-12)
        t=self.rng.normal(size=(25,12))
        a,_=Basis(y[ids]).directions(t@t.T,2)
        np.testing.assert_allclose(x@a,y@a,atol=1e-12)
        b,_=Basis(x[ids]).directions(t@t.T,2)
        self.assertGreater(np.linalg.norm(b.T@u),.001)

    def test_lexical_centering(self):
        d=self.x[::2]-self.x[1::2]
        g=self.x@self.x.T
        np.testing.assert_allclose(contrast(g),d@d.T,atol=1e-12)
        np.testing.assert_allclose(half(contrast(ucenter(g))),half(d@d.T),atol=1e-12)

    def test_adjustment_and_pair_deletion(self):
        t=self.x@self.x.T
        words=self.rng.normal(size=(len(half(t)),6))
        obj=Target(t,words)
        np.testing.assert_allclose(obj.words.T@obj.profile[2],0,atol=1e-12)
        other=self.rng.normal(size=(48,4))
        g=other@other.T
        scores=obj.score([t,g])
        np.testing.assert_allclose(scores[0],1)
        dropped=obj.jackknife(t,g)
        self.assertEqual(dropped.shape,(24,3))
        v=np.ones((48,48))-np.eye(48)
        z=nuisances(csr_matrix(self.x),["test data "+str(i) for i in range(48)],np.arange(48))
        with self.assertRaises(ValueError):
            Target(t,z)  # A target identical to the lexical control has no residual.
        counts=self.rng.uniform(size=(48,13))
        z=nuisances(csr_matrix(counts),["test data "+str(i) for i in range(48)],np.arange(48))
        obj=Target(t,z)
        np.testing.assert_allclose(obj.views(t+v)[1],obj.views(t)[1],atol=1e-12)
        v=obj.jackknife(t,g)
        sub=Target(t[2:,2:],nuisances(csr_matrix(counts[2:]),
                   ["test data "+str(i) for i in range(2,48)],np.arange(2,48)))
        np.testing.assert_allclose(v[0],1-sub.score([g[2:,2:]])[0],atol=1e-12)

    def test_sign(self):
        values=np.array([[[.21,.01,.02],[.1,.03,.0]],[[.2,.2,.3],[.1,.1,.4]]])
        np.testing.assert_allclose(gains(values),[[.11,-.02,.02],[-.1,-.1,.1]])


if __name__=="__main__":
    unittest.main()

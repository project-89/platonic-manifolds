import unittest
import numpy as np

from .prepare import ASPECTS, curate, fingerprint
from .passages import split
from .geometry import (Basis, agreement, profiles, compare, project, transfer, overlap, normalized)
from .analyze import kernels, drop_one
from .study import validate


class Aspects(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(851)
        self.x=self.rng.normal(size=(41,60))
        self.y=self.rng.normal(size=(41,15))

    def test_spans(self):
        a,b=split("A sulfonamide with potential activity. It is used for pain relief.")
        self.assertEqual((a,b),("A sulfonamide","It is used for pain relief."))
        spans=[a,a,b,b]
        rule=dict(sha256=fingerprint(spans),trim={"1":[2,len(a)]})
        self.assertEqual(curate(spans,rule)["ns"],"sulfonamide")
        with self.assertRaises(ValueError):
            curate(spans,rule)

    def test_disjoint(self):
        def row(s):
            return dict(key=s,scaffold=s,chebi=s+"a",ncit=s+"b",l3b=False,split=s,
                        **{a:s+a for a in ASPECTS})
        x,y=row("fit"),row("test")
        validate([x,y])
        for field in ("scaffold","key","cs","cf","chebi"):
            with self.assertRaises(ValueError):
                validate([x,{**y,field:x[field]}])

    def test_dual_svd(self):
        order=self.rng.permutation(len(self.y))
        for x in (self.x,self.x[:,:12]):
            y=self.y[order]
            u,s,_=np.linalg.svd((x-x.mean(0)).T@(y-y.mean(0)),full_matrices=False)
            v,d=Basis(x).directions(self.y@self.y.T,6,order)
            np.testing.assert_allclose(d,s[:6],atol=1e-10)
            self.assertAlmostEqual(overlap(u[:,:6],v),1.)

    def test_rotation(self):
        x=np.linalg.qr(self.x.T)[0]
        a,b=x[:,:4],x[:,4:8]
        rot=np.linalg.qr(self.rng.normal(size=(4,4)))[0]
        self.assertAlmostEqual(overlap(a@rot,b),0.)
        self.assertAlmostEqual(overlap(a@rot,(a+b)/np.sqrt(2)),.5)
        self.assertAlmostEqual(compare({k:a@rot for k in ASPECTS},4)["cs_nf"],1.)

    def test_positive_and_swapped(self):
        # Orthogonal factors with equal variance on the fit sample.
        x=np.linalg.qr((self.x-self.x.mean(0))[:,:8])[0]
        g={k:x[:,j:j+4]@x[:,j:j+4].T for k,j in zip(ASPECTS,(0,0,4,4))}
        basis=Basis(x)
        frames=basis.frames(g,4)
        test=self.rng.normal(size=(35,8))
        target={k:test[:,j:j+4]@test[:,j:j+4].T for k,j in zip(ASPECTS,(0,0,4,4))}
        z=project(test-basis.mean,frames)
        truth=profiles(target)
        for p in (None,np.arange(30).reshape(-1,2)):
            scores=transfer(z,profiles(target,p),4,p)
            for topic in ("s","f"):
                self.assertAlmostEqual(scores[topic+"_to_"+topic]["mean"],1.)
                self.assertGreater(scores["gain_"+topic],.6)
        swapped={a:z[a[0]+("s" if a[1]=="f" else "f")] for a in ASPECTS}
        self.assertLess(transfer(swapped,truth,4)["gain_f"],-.6)
        d=agreement(truth)
        self.assertAlmostEqual(d["same_minus_cross"],1.-d["cs_nf"])
        self.assertEqual(drop_one(target)["cs_ns"].shape,(35,))

    def test_kernel(self):
        x,t=kernels(np.array([[7],[3],[8]],np.uint8))
        np.testing.assert_allclose(np.diag(x@x.T),1)
        np.testing.assert_allclose(t[0],[1,2/3,0])

    def test_translate(self):
        x=self.x
        np.testing.assert_allclose(normalized(x@x.T),normalized((x+2)@(x+2).T),atol=1e-13)


if __name__=="__main__":
    unittest.main()

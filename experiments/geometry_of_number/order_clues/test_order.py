import unittest
import numpy as np

from .panel import make,check
from .measure import read,charts,cutoff,incidence
from .report import credit,extrema,choose,predict,decide


class Order(unittest.TestCase):
    def test_reserved(self):
        part = make(6708,3,4)
        check(part)
        t,y = part["truth"],part["clues"]
        u,v = part["probes"]["pairs"][t["reverse"]].T
        s = t["sizes"]
        self.assertTrue(np.all((s[0,u]<s[0,v])!=(s[1,u]<s[1,v])))
        degree = t["codes"].sum(1)
        for w in range(2):
            a,b = y["order"][0,w].T
            self.assertTrue(np.all(degree[a]!=degree[b]))
            self.assertTrue(np.all(s[w,a]<s[w,b]))
        y["order"][:,:,:,0] = u[0]
        with self.assertRaises(ValueError):
            check(part)

    def test_small(self):
        facts = np.array([[0,1,2],[0,0,3]])
        _,_,counts = incidence(4,facts)
        np.testing.assert_array_equal(counts,[[3,0],[1,0],[0,1],[0,1]])
        np.testing.assert_array_equal(cutoff(4,facts,[1]),[-2,0,0,0])
        np.testing.assert_array_equal(predict(np.eye(4),facts,[[1,0],[2,3],[0,0]]),[2,-1,3])
        np.testing.assert_array_equal(choose(np.array([[0,0,0],[3,2,1]])),[-1,0])

    def test_reversal(self):
        g = np.stack([np.eye(3),np.ones((3,3))])
        r = read(g,np.array([[0,1],[2,1]]))
        np.testing.assert_array_equal(r,[[-.5,1.,-.5],[0.,0.,0.]])
        np.testing.assert_array_equal(read(g,np.empty((0,2),dtype=int)),0.)
        signs = np.array([1,-1,1])
        np.testing.assert_array_equal(credit(r,signs)+credit(r,-signs),1.)

    def test_boundary(self):
        a = np.array([[1,-1,0,-2],[3,2,-1,-1]])
        forced,strict,width = extrema(a,np.array([1.,1.,-.5,-1.]))
        np.testing.assert_array_equal(forced,[1,0,1,1])
        np.testing.assert_array_equal(strict,[1,0,0,1])
        np.testing.assert_array_equal(width,[2,3,1,1])

    def test_stars(self):
        x = make(8685,3,4)["products"]
        grams,_,trace = charts(int(x["n"]),x["facts"],332)
        np.testing.assert_allclose(np.diagonal(grams,axis1=1,axis2=2),1.,atol=1e-11)
        self.assertGreater(np.max(trace["fixed_response"]),0)
        self.assertEqual(trace["residual"].shape,trace["weights"].shape)
        self.assertGreaterEqual(np.diff(trace["capital"],axis=0).min(),-1e-12)

    def test_gates(self):
        data = {"transfer_0":dict(forced=0.),"cutoff":dict(cut=.85),
                "transfer_256":dict(forced=.4,additive=.9,live=.72,fixed=.68,direct=.66,
                                    reassigned=.64,degree=.63,control=.5)}
        self.assertTrue(all(decide(data,{"a":data}).values()))
        cell = {**data,"transfer_256":{**data["transfer_256"],"fixed":.73}}
        self.assertFalse(decide(data,{"a":data,"b":cell})["plasticity"])

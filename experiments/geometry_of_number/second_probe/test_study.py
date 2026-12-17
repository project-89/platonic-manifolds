"""Synthetic examples, old calibration and a small order-four experiment only."""
import unittest
from unittest.mock import patch

import numpy as np

from ..living.run import encode
from ..turn_code import study as u
from . import reader as r, study as s, score


class SecondProbeTests(unittest.TestCase):
    def test_edges(self):
        knots = np.array([[0.,.004],[1.,.002]])
        for y,label in [(.007,0),(.002,1),(-.002,2),(-.007,3),(0.,-1),(-.004,-1)]:
            self.assertEqual(r.decide(y,0.,knots)["guess"],label)
        self.assertFalse(r.decide(.005,-1.,knots)["robust"])
        self.assertTrue(r.decide(.0051,-1.,knots)["robust"])
        self.assertFalse(r.decide(.002,.5,knots)["robust"])
        self.assertTrue(r.decide(.00401,.5,knots)["robust"])

    def test_bend(self):
        knots = np.array([[0.,.002],[.0005,.006],[.001,.002]])
        self.assertFalse(r.decide(.005,0.,knots)["robust"])

    def test_boundaries(self):
        # A and B conflict across waits for repeat only. C conflicts with itself.
        rows = [dict(wait=w,cue=0,truth=j,y=y,z=z,id=i) for i,(w,j,y,z) in
                enumerate([(1,0,0.,0.),(2,1,.002,.003),(3,1,.04,1.),(3,2,.04,1.)])]
        self.assertEqual(r.envelope(rows)["maximum"],2)
        self.assertEqual(r.envelope(rows,False)["maximum"],1)
        rows[1]["cue"]=1
        self.assertEqual(r.envelope(rows,False)["maximum"],2)
        rows[1].update(cue=0,truth=0)
        self.assertEqual(r.envelope(rows,False)["maximum"],2)

    def test_order_independent_probe(self):
        T=np.arange(4)[:,None]^np.arange(4)
        L=u.rot.layout(T)
        k=np.linspace(.3,2.,32).reshape(2,16)
        sites=np.array([[1,2,3],[2,3,1]])
        data=s.measure(L,sites,k)
        self.assertTrue(np.array_equal(data["repeat"],data["v"]))
        np.testing.assert_allclose(data["force"],(s.weights(L,sites[:,0])*k).sum(axis=1),
                                   atol=1e-13,rtol=0)

    def test_locked_calibration(self):
        self.assertEqual(s.design()["knots"].shape,(6,2))

    def test_split(self):
        with patch.object(s,"WAITS",(0,)):
            with self.assertRaises(ValueError):
                s.design()

    def test_scorer(self):
        data=dict(knots=np.array([[0.,.006],[2.,.002]]),fixed=[.006,.003])
        values=np.zeros((1,9,3))
        values[0,:4,0]=[.006,.002,-.002,-.006]
        values[:,:,1:]=1
        with patch.object(s,"WAITS",(1,2)):
            result=score.evaluate(data,{1:values,2:values},1.)
        self.assertFalse(result["primary"])
        self.assertTrue(result["full"])
        encode(result)


if __name__=="__main__":
    unittest.main()

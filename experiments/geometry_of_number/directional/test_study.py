"""Development fixtures use smaller tables, no assessment histories."""
import unittest
from unittest.mock import patch

import numpy as np

from . import study as d, score
from ..dimensions import study as rot


class TurnTest(unittest.TestCase):
    def test_sharp(self):
        sites = np.array([[0,1,2],[1,2,0]])
        y = np.array([[4.,-6.,.5,.06],[-.5,3.,2.,-.06]])
        signs = np.array([1,-1])
        m,r,blind,known = score.margins(y,sites,signs)
        np.testing.assert_array_equal(m, .5)
        np.testing.assert_array_equal(r, .06)
        np.testing.assert_allclose(known, .5-rot.FLOOR)
        stress = np.array([[0.,0.,-1.,1.],[1.,0.,0.,-1.]])
        for diff, good in [(-1e-9,True),(1e-9,False)]:
            pred = score.read(y+(blind[:,None]+diff)*stress,sites[:,:2])
            self.assertEqual((pred[:,1]==signs).tolist(), [good]*2)

    def test_silent(self):
        L = rot.layout(np.arange(4)[:,None]^np.arange(4))
        jobs = np.array([[0,0,1,0],[0,0,0,0]])
        h = d.write(L,np.array([[1,2,3]]),jobs,1,"live")
        q, k = rot.evolve(L,h["q"][7],h["K"][7],.25)
        np.testing.assert_allclose(k,h["K"][8],rtol=0,atol=1e-14)
        np.testing.assert_array_equal(q,h["q"][8])
        np.testing.assert_array_equal(h["q"][:,1], np.broadcast_to(q[0],h["q"][:,1].shape))

    def test_observer_order(self):
        L = rot.layout(np.arange(4)[:,None]^np.arange(4))
        sites=np.array([[[1,2,3],[2,1,3]]])
        k = np.broadcast_to(np.arange(1.,17.),(1,2,16)).copy()
        k[...,6] += .2
        v = d.observe(L,sites,k)["v"]
        np.testing.assert_allclose(v[...,3]/d.SCALE,d.circulation(sites,k),atol=1e-12)
        np.testing.assert_array_equal(v[:,::-1],d.observe(L,sites[:,::-1],k)["v"])

    def test_fixture_recompute(self):
        # Exercise the entire scoring path on relabeled, overlapping 8-site fixtures.
        data = d.design()
        data.update(table=np.arange(8)[:,None]^np.arange(8),
                    triangles=np.array([[1,2,3],[4,2,6],[1,5,4],[5,2,7],[5,6,3]]),
                    noise=np.random.default_rng(23).uniform(-1,1,(5,d.DRAWS,8)))
        with patch.object(d,"design",return_value=data), patch.object(score,"design",return_value=data):
            raw = {m:d.simulate(1,m) for m in d.MODES}
            result = score.summarize(data,raw)
            self.assertLess(result["checks"]["refine_isolated"],1e-6)
            self.assertEqual(result["groups"]["apart"]["exact"]["isolated"],
                             result["groups"]["apart"]["exact"]["fine_isolated"])
            self.assertEqual(result["groups"]["repeat_opposed"]["exact"]["register"],[0,2,0])
            self.assertEqual(result["groups"]["shared"]["exact"]["averaged"],[0,0,0])
            self.assertEqual(result["groups"]["repeat_opposed"]["exact"]["live"][2],0)
            self.assertEqual(0,result["sweep"]["0.001"]["repeat_opposed"]["sampled"]["live"][2])

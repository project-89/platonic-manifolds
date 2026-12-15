"""Analytic and split checks for I5H. No fits on the held-out panel."""
import math
import unittest

import numpy as np

from .measure import GROUPS, components, panel, sensitivity, strata, weights
from .panel import possible
from .report import credit, decision, describe
from .sources import RT, energy, parse


class Matched(unittest.TestCase):
    def test_units_and_censoring(self):
        self.assertAlmostEqual(RT,2478.96,places=2)
        self.assertAlmostEqual(energy(1./RT),0.)
        self.assertAlmostEqual(energy(math.e/RT),-RT/4184)
        self.assertEqual(parse("1.3&times;10<sup>&#8722;5</sup>"),1.3e-5)
        self.assertIsNone(parse("&gt; 1.3&times;10<sup>&#8722;5</sup>"))
        self.assertIsNone(parse(""))

    def test_balance_and_ties(self):
        a = np.array([1,1,1,-1,0,0])
        w = weights(a)
        np.testing.assert_allclose(w,[1/9,1/9,1/9,1/3,1/6,1/6])
        for order in (a,-a):
            self.assertAlmostEqual(float(credit(order)@w),.5)
        self.assertEqual(strata([dict(logp=1.3,dg=-4),dict(logp=1.3+1e-14,dg=-7)])[0],0)
        with self.assertRaises(ValueError):
            weights(np.array([0,1]))

    def test_panel(self):
        groups = panel()
        self.assertEqual([len(groups[k])//2 for k in GROUPS],[19,3,33])
        for name in GROUPS:
            rows = groups[name]
            a = strata(rows)
            self.assertAlmostEqual(float(credit(a)@weights(a)),.5)
            for r,s in zip(rows[::2],rows[1::2]):
                self.assertTrue(possible(r,s))
                self.assertFalse(possible(r,{**s,"logp":r["logp"]+.251}))
                self.assertFalse(possible(r,{**s,"dg":0.0}))
        r = groups["henry"]
        blocks = components(r)
        self.assertEqual(len(blocks),8)
        self.assertEqual(sorted(sum(blocks,[])),list(range(19)))
        self.assertEqual(sensitivity(r).sum(),8)
        self.assertEqual((strata(r)==0).sum(),6)

    def test_joint_gate(self):
        w = weights(np.array([1,1,-1]))
        raw = np.zeros((20,3))
        raw[0,:] = [1,0,1]
        stats = describe(raw,w)
        self.assertEqual(stats["tail"],.05)
        self.assertEqual(stats["gain"],.75)
        self.assertEqual(stats["accuracy"],.875)
        stats["omit_gains"] = [.02,.3]
        def run(**update):
            return decision({"AB":stats,"BA":dict(stats,**update)},"AB")
        self.assertEqual(run(),"supported")
        self.assertEqual(run(gain=-.01),"missed")
        self.assertEqual(run(omit_gains=[-.01]),"inconclusive")
        self.assertEqual(run(accuracy=.5),"inconclusive")
        self.assertEqual(run(tail=.051),"inconclusive")


if __name__=="__main__":
    unittest.main()

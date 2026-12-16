import unittest

import numpy as np

from ..living.worlds import incidence
from . import memory as m


class MemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = m.simulate(8, 43, dev=True)
        cls.s = m.summarize(cls.r)

    def test_mirrors(self):
        u = self.r["pulses"]
        np.testing.assert_array_equal(u[:,0::2], u[[0,2,1,3,4],1::2])
        np.testing.assert_array_equal(u[[0,3,4],:,0], u[[0,3,4],:,1])
        np.testing.assert_array_equal(u[1], -u[2])
        self.assertLess(self.s["checks"]["live_pair_work_gap"],1e-10)

    def test_blanks(self):
        read = self.s["washes"][m.PRIMARY]["read"]
        for key in ("write_fixed","erase","move","both_double"):
            self.assertEqual(read[key][1]["tied"],8)
        self.assertTrue(np.all(self.r["frozen_wash_k"] == 1.))

    def test_transplant_and_derivative(self):
        self.assertLess(self.s["checks"]["analytic"],2e-7)
        self.assertTrue(np.all(self.r["w2_reset_x"][0,0] == 0.))
        np.testing.assert_allclose(self.r["w2_swap_x"],self.r["w2_reset_x"][:,:,np.arange(8)^1],
                                   rtol=0.,atol=1e-12)
        np.testing.assert_array_equal(self.r["w2_reset_x"], self.r["w2_restore_x"])

    def test_independent_clones(self):
        rows = self.r["rows"]
        B = incidence(17,rows)
        x, k = self.r["live_wash_x"][2], self.r["live_wash_k"][2]
        old = (x.copy(), k.copy())
        cond = m.conditions(x,k,np.ones_like(k))
        p = m.probes(B,rows[0,0],dict(reversed(list(cond.items()))),1)
        for key in p:
            np.testing.assert_allclose(self.r["w2_"+key],p[key],atol=1e-12,rtol=0.)
        np.testing.assert_array_equal(x,old[0])
        np.testing.assert_array_equal(k,old[1])

    def test_refine(self):
        rows = self.r["rows"]
        B = incidence(17,rows)
        alt = m.write(B,self.r["pulses"],1.,2)
        np.testing.assert_allclose(alt["wash_k"],self.r["live_wash_k"],atol=1e-5,rtol=0.)
        x, k = alt["wash_x"][2], alt["wash_k"][2]
        other = m.probes(B,rows[0,0],{"reset":(np.zeros_like(x),k,1.)},2)
        np.testing.assert_allclose(m.derivative(other["reset_x"])[1],
                                   m.derivative(self.r["w2_reset_x"])[1],atol=1e-6,rtol=0.)

    def test_development(self):
        with self.assertRaises(ValueError):
            m.simulate(4,43)

    def test_ties(self):
        s = m.score(np.array([m.FLOOR,-m.FLOOR,1.,1.]),np.ones(4))
        self.assertEqual((s["correct"],s["tied"],s["pairs"]),(2,2,1))

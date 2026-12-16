import unittest
import numpy as np
from . import probe, tables
from ..living.run import encode


class ProbeTests(unittest.TestCase):
    def test_held_construction_only(self):
        for n in (8,16):
            info=tables.summarize(tables.assessment(n,31))
            for t in ("two","closed"):
                self.assertTrue(info[t]["latin"] and info[t]["commutative"])
                self.assertEqual(info[t]["gram_max_abs"],0.)
                self.assertEqual(info[t]["diagonal"],info["xor"]["diagonal"])
            self.assertEqual(info["closed"]["undo_failures"],0)
            self.assertEqual(info["closed"]["associativity_failures"]>0,n==16)

    def test_small_relabelings(self):
        w=tables.assessment(8,31)
        ids=w["ids"]
        for src,dst,perm in (("xor","closed",[0,1,2,7,4,5,6,3]),
                             ("trade","two",[0,3,2,5,4,7,6,1])):
            rename=ids[np.array(perm)][np.argsort(ids)]
            np.testing.assert_array_equal(rename[w[src]],w[dst][np.ix_(rename,rename)])

    def test_joint(self):
        raw=probe.simulate(8,31,"joint",dev=True)
        record=probe.summary(raw,"joint",dev=True)
        encode(record)
        for scores in record["scores"].values():
            for a in probe.AMPLITUDES:
                self.assertLess(scores[str(a)]["formula_error"],1e-12)
        self.assertEqual(record["scores"]["xor"]["live"]["correct"],21)

    def test_memory(self):
        raw=probe.simulate(8,32,"memory",dev=True)
        record=probe.summary(raw,"memory",dev=True)
        encode(record)
        self.assertEqual(record["scores"]["xor"]["erase"]["ties"],42)
        t,u = raw["xor"],raw["cyclic"]
        self.assertEqual(record["scores"]["cyclic"]["reset"]["changed"]["questions"],
                         int(np.count_nonzero((t!=u) & ~np.eye(8,dtype=bool))))
        self.assertEqual(record["scores"]["trade"]["reset"]["correct"],34)
        self.assertEqual(record["scores"]["xor"]["reset"]["correct"],42)
        self.assertEqual(record["scores"]["xor"]["donor"]["correct"],42)

    def test_step_and_clone_order(self):
        B=tables.incidence(tables.make(16,31)["trade"])
        for mode in ("memory","joint"):
            make = (lambda r: probe.memory(B,31,r)) if mode=="memory" else (lambda r: probe.joint(B,r))
            exact=make(2)
            base=make(1)
            for arm in probe.MODES:
                for name in ("x","k"):
                    key=arm+"_"+name
                    np.testing.assert_allclose(exact[key],base[key],atol=1e-5,rtol=0.)
            if mode=="memory":
                k=base["live_k"][-1]
                inv=probe.slopes(B,np.zeros((16,16)),k[::-1])
                np.testing.assert_allclose(inv[:,::-1],base["reset_velocity"],atol=1e-12,rtol=0.)
                np.testing.assert_allclose(probe.slope(exact["reset_velocity"]),
                                           probe.slope(base["reset_velocity"]),atol=1e-5,rtol=0.)

    def test_ties(self):
        q,gap=probe.pick(np.array([[0.,1.,1.],[1.,3.,-1.]]),np.array([0,2]))
        self.assertEqual(q.tolist(),[-1,0])
        self.assertEqual(gap.tolist(),[0.,2.])

    def test_split(self):
        with self.assertRaises(ValueError):
            probe.simulate(8,31,"memory")

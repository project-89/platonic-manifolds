"""Synthetic instruments, prior calibration and a small independent trajectory only."""
import unittest
from unittest.mock import patch

import numpy as np

from ..living.run import encode
from ..second_probe import study as base
from ..turn_code import study as u
from . import score, study as s


class CrossedTests(unittest.TestCase):
    def test_design_split(self):
        d = s.design()
        self.assertEqual(len(d["waits"]),9)
        self.assertFalse(np.isin(d["remote"],d["sites"]).any())
        self.assertTrue(np.array_equal(d["knots"],base.design()["knots"]))
        with patch.object(s,"WAITS",(104,)):
            with self.assertRaises(ValueError):
                s.design()

    def test_mean_change(self):
        sites = np.array([[1,2,3],[1,2,3]])
        T = np.arange(8)[:,None]^np.arange(8)
        L = u.rot.layout(T)
        k = np.random.default_rng(753).uniform(.5,2.5,(2,64))
        shift = s.equalize(k)
        np.testing.assert_allclose(shift.mean(1),s.TARGET)
        for tap in (np.array([1,1]),np.array([6,6])):
            gain = base.weights(L,tap).sum(axis=1)
            a,b = [s.remote_measure(L,sites,tap,K) for K in (k,shift)]
            np.testing.assert_allclose(a["v"],b["v"],atol=1e-13)
            np.testing.assert_allclose((b["force"]-a["force"])/gain,s.TARGET-k.mean(1),atol=1e-13)

    def test_small_fork(self):
        data = dict(table=np.arange(4)[:,None]^np.arange(4),sites=np.array([[1,2,3]]))
        pre = s.prefix(data,"live",.95,(3,5))
        score.check_prefix(data,"live",.95,(3,5),pre)
        np.testing.assert_allclose(pre["wait_5"],u.idle(pre["K"][-1],5,4,1))
        with self.assertRaises(ValueError):
            score.check_prefix(data,"live",1.,(3,5),pre)

    def test_clocks_and_cells(self):
        rows = [dict(id=i,wait=w,cell=i,cue=0,truth=i,y=.003,z=z,remote_z=.005,
                     mean=z,matched_y=.003,matched_z=.005,far_z=.005)
                for i,(w,z) in enumerate([(2,.3),(2,.4),(4,.4)])]
        self.assertEqual(score.envelope(rows,"local")["maximum"],2)
        self.assertEqual(score.envelope(rows,"clock")["maximum"],2)
        self.assertEqual(score.envelope(rows,"remote")["maximum"],1)
        self.assertEqual(score.envelope(rows[:2],"clock")["maximum"],1)
        self.assertEqual(score.envelope(rows[:2],"local")["maximum"],2)

    def test_comparison(self):
        data = s.design()
        batch = np.zeros((3,9,7))
        batch[:,:,1:] = 2.
        batch[:,:4,0] = batch[:,:4,4] = [.009,.002,-.002,-.009]
        schedule = (2,18,34)
        with patch.object(s,"WAITS",schedule):
            values = {(name,w):batch.copy() for name in s.BIRTH for w in schedule}
            result = score.evaluate(data,values)
            encode(result)
            self.assertEqual(result["changed"]["scores"]["local"]["n"],72)
            self.assertFalse(result["verdict"]["specific"])
            self.assertFalse(result["verdict"]["information"])
            values["high",2][:,:,2]=.4
            self.assertEqual(score.totals(score.cases(data,values),"local"),
                             result["pooled"]["scores"]["local"])


if __name__=="__main__":
    unittest.main()

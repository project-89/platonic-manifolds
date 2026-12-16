import unittest

import numpy as np

from . import measure as m, report as r
from .panel import match, direction, last
from .language import choose, directions


class Balance(unittest.TestCase):
    def test_order_and_mass_ties(self):
        a,b = dict(mp=3,dg=-6,mass=103),dict(mp=50,dg=-8,mass=107)
        self.assertEqual(direction(a,b,"melting"),1)
        self.assertEqual(direction(b,a,"hydration"),-1)
        self.assertEqual(direction(a,dict(b,mass=103.00001),"melting"),0)

    def test_balance_preserving_reassignment(self):
        h = np.repeat([0,1,2],[2,6,4])
        sign = np.array([1,-1]*6)
        flips = m.flips_for(h,sign,np.random.default_rng(4))
        np.testing.assert_array_equal(flips[0],0)
        self.assertGreater(len(np.unique(flips,axis=0)),100)
        for k in range(3):
            ix = h==k
            np.testing.assert_array_equal(((1-2*flips[:,ix])*sign[ix]).sum(1),0)

    def test_text_calibration_order(self):
        a,b = np.indices((3,3)).reshape(2,9)
        train = np.tile(np.c_[a,b].astype(float),(3,1,1))
        v = np.arange(3.)
        cal = np.array([np.c_[v*i,np.zeros(3)] for i in (-1,-1,1,1,-1,1)]+
                       [np.c_[np.zeros(3),v*i] for i in (1,-1,-1,-1,1,1)])
        order,score = choose(train,cal)
        np.testing.assert_array_equal(order[:,:3],[[2,3,5],[0,4,5]])
        np.testing.assert_allclose(abs(score),1.)
        for n in (0,1):
            np.testing.assert_array_equal(directions(train,n)[:,:,:,1-n],0)

    def test_selection_and_balance(self):
        body = m.panel()
        refs = last.panel()
        seen = {r["ik14"] for r in refs["rows"]}
        self.assertTrue(seen.isdisjoint(r["ik14"] for r in body["rows"]))
        for group,task,ix in m.panel_indices(body):
            self.assertEqual(len(set(ix.ravel())),ix.size)
            subset = [r for r in body["rows"] if r["group"]==group]
            if subset:
                shift = body["rows"].index(subset[0])
                np.testing.assert_array_equal(ix-shift,match(subset,task))
            bins = {}
            for i,j in ix:
                a,b = body["rows"][i],body["rows"][j]
                k = a["bands"][m.TASKS.index(task)]
                if group.endswith("_gap"):
                    k = (k,int(abs(a["mass"]-b["mass"])//25))
                bins[k] = bins.get(k,0)+direction(a,b,task)
            self.assertTrue(bins and not any(bins.values()))

    def test_both_directions_and_paired_advantage(self):
        raw = {k:np.zeros((1000,4)) for k in [*m.ARMS,*m.EXTRA]}
        raw["atlas"][0] = [1,1,-1,1]
        def score():
            return r.assignment(raw,{},np.arange(4),np.array([1,1,-1,-1]))["atlas"]
        self.assertFalse(score()["transfer"])
        raw["atlas"][0,2] = 1
        self.assertTrue(score()["beyond"])
        raw["ordinal"] = raw["atlas"].copy()
        self.assertFalse(score()["beyond"])

    def test_reference_inputs(self):
        body,rows,n,data,words = m.inputs()
        self.assertEqual(n,120)
        self.assertEqual(len(rows),n+len(body["rows"]))
        self.assertEqual(data["live"].shape,(len(rows),512))
        np.testing.assert_allclose(words["atlas"][:3],words["legacy"][:3],atol=1e-12,rtol=0)


if __name__=="__main__":
    unittest.main()

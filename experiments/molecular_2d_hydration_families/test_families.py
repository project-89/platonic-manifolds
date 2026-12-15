import unittest

import numpy as np

from .panel import GROUPS, panel, flatten, proposals, conflicts, choose
from .measure import WORDS, ROUTES, PERMS, old, prev, crossed, wording
from .report import average, populations, credit, decision


class FamilyTest(unittest.TestCase):
    def test_crossed_matches_two_wording_implementation(self):
        rng = np.random.default_rng(204)
        bands = np.array([[i,j] for i in range(5) for j in range(5) if i!=j]+[[1,2],[2,0]])
        x = old.normalized(rng.normal(size=(len(bands),7)))
        y = rng.normal(size=(4,5,13))
        swaps = rng.choice([-1.,1.],size=(3,20))
        swaps[0] = 1
        actual = crossed(x,y,bands,swaps)
        for ix,route in enumerate(ROUTES):
            two = y[[WORDS.index(c) for c in route]]
            v = old.polar_scores(x,two,bands,swaps)
            np.testing.assert_allclose(actual["scores"][ix],v["scores"][1],atol=1e-12)
            np.testing.assert_allclose(actual["assignments"][ix],v["assignments"][0,old.PERMS[:,4]==4],
                                       atol=1e-12)
        self.assertEqual(len(PERMS),24)

    def test_deletion_can_flip_sign(self):
        routes = np.array([1. if r[0]=="A" else -.25 for r in ROUTES])
        full,drop = average(routes)
        self.assertEqual(full,1/16)
        self.assertEqual(drop["A"],-.25)
        self.assertEqual(credit(full),1.)
        self.assertEqual(credit(routes).mean(),.25)

    def test_token_coordinates(self):
        example = {name:dict(vocabulary=np.array(v),counts=np.tile([2,3],(10,1)))
                   for name,v in [("AB",[1,3]),("CD",[3,6])]}
        counts = wording(example,"counts")
        np.testing.assert_array_equal(counts[0,0],[2,3,0])
        np.testing.assert_array_equal(counts[3,0],[0,2,3])
        ids = wording(example,"distinct").reshape(20,20)
        np.testing.assert_array_equal(ids@ids.T,np.eye(20))

    def test_actual_panels(self):
        groups = panel()
        rows = flatten(groups)
        self.assertEqual(len(set(r["ik14"] for r in rows)),100)
        self.assertEqual([len(groups[k])//2 for k in GROUPS],[7,18,25])
        pairs = list(zip(rows[::2],rows[1::2]))
        self.assertFalse(conflicts(pairs))
        self.assertTrue(conflicts([pairs[0],pairs[0]]))
        self.assertEqual(len(flatten(choose(proposals(rows)))),100)
        order = np.concatenate([prev.strata(groups[k]) for k in GROUPS])
        for name,ix,w in populations(groups,order):
            self.assertAlmostEqual(float(w@credit(order[ix])),.5)
            if name in ("indirect","screened","distant"):
                self.assertGreaterEqual(ix.min(),7)
                self.assertAlmostEqual(w[ix<25].sum(),.5)

    def test_joint_rule(self):
        x = dict(gain=.02,accuracy=.6,tail=.05,strata={"reverses":dict(gain=.01)},
                 omit={k:dict(gain=.01) for k in WORDS})
        panels = {k:dict(arms={"qwen":x}) for k in (*GROUPS,"indirect")}
        self.assertEqual(decision(panels,"qwen")["verdict"],"supported")
        x["strata"]["reverses"]["gain"] = 0
        self.assertEqual(decision(panels,"qwen")["verdict"],"inconclusive")
        x["gain"] = 0
        self.assertEqual(decision(panels,"qwen")["verdict"],"missed")

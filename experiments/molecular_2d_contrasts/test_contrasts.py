import unittest

import numpy as np

from experiments.molecular_2d_anchors.report import credited
from .measure import directed, edges, load_panel, reference_sets
from .report import credit, split


class Contrasts(unittest.TestCase):
    def test_panel(self):
        p = load_panel()
        rows = p["rows"]
        tri = np.array(p["triples"])
        self.assertEqual(len(set(tri.ravel())),165)
        for ids in tri:
            self.assertEqual(len({tuple(rows[i][k] for k in ("length","atlas_length","atc"))
                                  for i in ids}),1)
        for c in p["crossed"]:
            i, *others = c["indices"]
            self.assertEqual([rows[j]["atc"]==rows[i]["atc"] for j in others],
                             [True,True,False,False])
            for key,cap in (("spelling",.03),("chemistry",.06)):
                a,b,x,y = c[key]
                self.assertLessEqual(max(abs(a-x),abs(b-y)),cap)
            self.assertGreaterEqual(c["spelling"][0]-c["spelling"][1],.10)
        self.assertEqual(reference_sets().shape,(25,96))

    def test_roles(self):
        p = load_panel()
        x,y = np.random.default_rng(23).normal(size=(2,len(p["rows"]),7))
        t,c,s = split(directed(x,y,edges(p))[None],p)
        ix = np.asarray(p["triples"])
        np.testing.assert_array_equal(t[0].mean(-1),credited(x[ix] @ y[ix].transpose(0,2,1)))
        for k,row in enumerate(p["crossed"]):
            i,*js = row["indices"]
            for h,j in enumerate(js):
                np.testing.assert_array_equal(c[0,k,h],[(x[i] @ y[i])>(x[i] @ y[j]),
                                                        (x[j] @ y[j])>(x[j] @ y[i])])
        self.assertEqual(s.shape,(1,30))

    def test_ties_and_reversal(self):
        np.testing.assert_allclose(credit(np.array([[0,0],[0,.1],[-.5e-10,.9e-10],[.1,-.1]])),
                                   [1/3,.5,.5,0])
        query = np.array([.6,.8])
        candidates = np.stack([query,[0.,1.]])
        correct = candidates[0]-candidates[1]
        self.assertGreater(query[1]**2,query[0]**2)
        np.testing.assert_allclose(np.eye(2) @ correct,[.6,-.2])
        self.assertAlmostEqual(query @ correct,.2)

"""Controlled examples with known joint-assignment and crossed-language behavior."""
from itertools import combinations
import unittest

import numpy as np

from .measure import contrast, normalized, polar_scores
from .panel import REFERENCES as N, possible
from .prepare import panel
from .report import credit, ranks, summarize_fit, verdict


class Hydration(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(75)
        self.bands = np.tile(np.array(list(combinations(range(5),2))),(2,1))
        self.x = normalized(rng.normal(size=(20,8)))
        self.y = rng.normal(size=(2,5,15))
        self.sign = np.stack([np.ones(10),-np.ones(10)])

    def test_partial_polar_matches_full_svd(self):
        result = polar_scores(self.x,self.y,self.bands,self.sign)
        for i,a in enumerate(self.y):
            ta = contrast(a,self.bands)
            u,s,vh = np.linalg.svd(self.x[:10].T@ta[:10],full_matrices=False)
            self.assertEqual((s>1e-10*s[0]).sum(),4)
            p = self.x[10:]@u[:,:4]@vh[:4]
            for j,b in enumerate(self.y):
                expected = np.sum(p*contrast(b,self.bands[10:]),axis=1)
                np.testing.assert_allclose(result["scores"][2*i+j],[expected,-expected],atol=1e-12)

    def test_disjoint_words_and_permutation(self):
        words = np.eye(10).reshape(2,5,10)
        x = contrast(words[0],self.bands)
        z = polar_scores(x,words,self.bands,self.sign)["scores"]
        np.testing.assert_allclose(z[[0,3],0],1.,atol=1e-12)
        np.testing.assert_allclose(z[[1,2]],0.,atol=1e-12)
        np.testing.assert_array_equal(credit(z[[1,2]]),.5)
        reordered = words[:,[3,2,4,0,1]]
        np.testing.assert_allclose(polar_scores(x,reordered,self.bands,self.sign)["scores"],z,atol=1e-12)

    def test_shared_and_reversed_meaning(self):
        x = contrast(self.y[0],self.bands)
        for sign in (-1,1):
            words = np.stack([self.y[0],sign*self.y[0]+1.5])
            z = polar_scores(x,words,self.bands,self.sign)["scores"]
            np.testing.assert_allclose(z[[0,3],0],1.,atol=1e-12)
            np.testing.assert_allclose(z[[1,2],0],sign,atol=1e-12)

    def test_statistics(self):
        margins = np.vstack([np.ones(2),np.zeros((19,2))])
        stats = summarize_fit(margins,np.array([[0,1],[1,1]]))
        self.assertEqual(stats["tail"],.05)
        self.assertEqual(stats["accuracy"]["delta"],.5)
        self.assertEqual(stats["margin"]["interval"],[1.,1.])
        self.assertEqual(ranks(np.array([[2,0],[0,2],[0,0]]))["at_least_as_good"],2)
        results = {"AA":{"all":stats},"BB":{"all":summarize_fit(-margins,np.array([[0,1]]))}}
        self.assertEqual(verdict(results,["AA"]),"supported")
        self.assertEqual(verdict(results,["AA","BB"]),"missed")

    def test_pairs(self):
        rows = panel()["rows"]
        self.assertEqual(len(rows),338)
        self.assertFalse({r["ik14"] for r in rows[:2*N]} & {r["ik14"] for r in rows[2*N:]})
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertTrue(possible(a,b))
            self.assertFalse(possible(a,{**b,"band":a["band"]}))
            self.assertFalse(possible(a,{**b,"mass":1.11*a["mass"]}))
            self.assertFalse(possible(a,{**b,"heavy":a["heavy"]+1}))


if __name__=="__main__":
    unittest.main()

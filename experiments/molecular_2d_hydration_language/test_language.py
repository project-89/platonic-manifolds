import unittest

import numpy as np

from .measure import i, jr, transfer, hollow, neighborhoods, j, ARMS
from .report import describe_trial


class LanguageTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(55)
        self.x = i.old.normalized(rng.normal(size=(24,9)))
        self.y = rng.normal(size=(8,5,11))
        self.bands = np.array([[a,b] for a in range(5) for b in range(5) if a!=b]+
                              [[1,2],[0,3],[0,1],[2,3]])
        self.swaps = np.vstack((np.ones(20),rng.choice([-1.,1.],size=(11,20))))

    def test_against_two_scale_fit(self):
        v = transfer(self.x,self.y,self.bands,self.swaps,4)
        all_scores = []
        for a in range(4):
            for b in range(4,8):
                z = i.old.polar_scores(self.x,self.y[[a,b]],self.bands,self.swaps)
                all_scores.append(z["scores"][1])
        np.testing.assert_allclose(v["margins"],np.mean(all_scores,0),atol=1e-12)
        np.testing.assert_allclose(v["permutations"].mean(0),0,atol=1e-12)
        np.testing.assert_allclose(jr.credit(v["permutations"]).mean(0),.5)

    def test_disjoint_labels_and_order(self):
        y = np.eye(40).reshape(8,5,-1)
        v = transfer(self.x,y,self.bands,self.swaps,4)
        np.testing.assert_allclose(v["margins"],0,atol=1e-12)
        seq = np.tile(np.arange(5.),(8,1))[:,:,None]
        a = transfer(self.x,seq,self.bands,self.swaps,1)
        b = transfer(self.x,seq**3,self.bands,self.swaps,1)
        np.testing.assert_allclose(a["margins"],b["margins"],atol=1e-12)
        self.assertEqual(describe_trial(np.ones(1000))["tail"],1.)

    def test_test_wordings_never_fit(self):
        a = transfer(self.x,self.y,self.bands,self.swaps,4)
        self.y[4:] *= -1
        b = transfer(self.x,self.y,self.bands,self.swaps,4)
        np.testing.assert_allclose(a["prior"],b["prior"])
        np.testing.assert_allclose(a["margins"],-b["margins"],atol=1e-12)

    def test_hollow_and_permute(self):
        x = self.x[:10]
        g = hollow(x)
        np.testing.assert_allclose(g.diagonal(),0)
        np.testing.assert_allclose(g.sum(0),0,atol=1e-12)
        self.assertAlmostEqual(float((g*g).sum()),1)
        np.testing.assert_allclose(hollow(x+2),g,atol=1e-12)
        np.testing.assert_allclose(hollow(x[::-1]),g[::-1,::-1],atol=1e-12)

    def test_no_map_uses_pair_offsets(self):
        rng = np.random.default_rng(57)
        data = {k:rng.normal(size=(j.M+10,12)) for k in ("live","fixed","descriptors")}
        bands = np.vstack((np.tile([2,3],(i.N,1)),[[1,2],[0,1],[3,2],[2,0],[3,0]]))
        ix = np.array([0,2,3,4])
        words = {k:self.y for k in ARMS}
        result = neighborhoods(data,bands,words,ix)
        gram = hollow(data["live"][j.M:][(2*ix[:,None]+[0,1]).ravel()])
        for draw in (0,1,23):
            b = bands[i.N:][ix].copy()
            rev = result["flips"][draw].astype(bool)
            b[rev] = b[rev,::-1]
            expected = np.sum(gram*hollow(self.y[6,b.ravel()]))
            self.assertAlmostEqual(expected,result["cka"][0,draw,0,2])

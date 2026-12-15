"""Regression checks for matched controls, exact tails and recipient weighting."""
import itertools
import unittest

import numpy as np

from .analysis import exact_tail, holm, load_panel, subset
from .maps import controls
from .panel import grams


class NameControls(unittest.TestCase):
    def test_matching(self):
        p = load_panel()
        rows = p["rows"]
        self.assertEqual(len(set(x["group"] for x in rows)),len(rows))
        for e in p["pairs"]:
            a,b = rows[e["i"]],rows[e["j"]]
            for k in ("label","stems","lengths"):
                self.assertEqual(a[k],b[k])
            self.assertLessEqual(abs(len(a["subject"])-len(b["subject"])),2)
            self.assertLessEqual(abs(a["closest_spelling"]-b["closest_spelling"]),.15)
            self.assertEqual(bool(grams(a["subject"]) & grams(b["subject"])),e["strict"])
        self.assertEqual(sum(e["strict"] for e in p["pairs"]),18)
        self.assertEqual(len({x["prior_id"] for x in rows}),68)
        self.assertTrue(all(x["supplementary"] for x in rows))

    def test_subsets(self):
        p = load_panel()
        self.assertEqual(subset(p,"mechanism").tolist(), [0,1,2,3,4,18,19,20,21,22])
        self.assertEqual(subset(p,"name").tolist(), list(range(34)))

    def test_permutations(self):
        c = controls(34)
        self.assertCountEqual(c["shuffle"],range(768))
        self.assertFalse(np.any(c["shuffle"]==np.arange(768)))
        self.assertCountEqual(c["donor"].ravel(),range(68))
        self.assertFalse(np.any(c["donor"]//2==np.arange(34)[:,None]))

    def test_exact_tail(self):
        rng = np.random.default_rng(928)
        for size in (1,4,10):
            signs = np.array(list(itertools.product((-1,1),repeat=size)))
            for _ in range(5):
                x = rng.integers(0,3,(3,size))/2
                d = (2*x-1).sum(axis=0)
                self.assertEqual(exact_tail(x),np.mean(signs@d>=d.sum()))
        self.assertEqual(exact_tail(np.full((3,10),.5)),1.)
        self.assertEqual(exact_tail(np.ones((3,10))),2**-10)

    def test_holm(self):
        self.assertEqual(holm(dict(a=.5,b=.01,c=.08,d=.10)),
                         dict(b=.04,c=.24,d=.24,a=.5))


if __name__=="__main__":
    unittest.main()

import unittest
import numpy as np

from experiments.molecular_2d_differences.measure import polar
from experiments.molecular_2d_differences.prepare import design as previously
from .measure import measure_maps, permutations, length, delta
from .prepare import design
from .report import credit, pairs, readout
from .targets import folds, coefficient


class Tests(unittest.TestCase):
    def test_panel(self):
        p,sets = design()
        old = previously()[0]["rows"]
        rows = p["rows"]
        self.assertEqual((len(rows),p["primary"],p["stems"]), (1162,195,149))
        for key in ("subject","ik14","chembl_id"):
            seen = {x[key] for x in rows}
            self.assertEqual(len(seen),len(rows))
            self.assertFalse(seen.intersection(x[key] for x in old))
        for i,(a,b) in enumerate(zip(rows[0::2],rows[1::2])):
            self.assertEqual(a["stem"]==b["stem"],i<p["primary"])
            self.assertLess(p["similarity"][i],.4)
            self.assertFalse(a["scaffold"] and a["scaffold"]==b["scaffold"])
            self.assertEqual((a["length"],a["atlas_length"]),(b["length"],b["atlas_length"]))
        self.assertTrue(all(len(set(s))==96 for s in sets))

    def test_direct(self):
        rng = np.random.default_rng(1)
        x,y = rng.normal(size=(2,7,19))
        q,t = rng.normal(size=(2,10,19))
        lens = np.array([2,2,3,4,3,4,4])
        draws = permutations(lens,9,4)
        for row in draws[-4:]:
            np.testing.assert_array_equal(lens[row],lens)
        v = measure_maps(x,y,q,{"raw":t},draws)
        margins, cosines = [], []
        for ix in draws:
            z = polar(x,y[ix],q)[0]
            scores = np.einsum("pij,pkj->pik",z.reshape(-1,2,19),t.reshape(-1,2,19))
            true = scores[:,[0,1],[0,1]]
            false = scores[:,[0,1],[1,0]]
            margins.append((true-false).ravel())
            cosines.append(np.sum(delta(z)*delta(t),axis=1)/(length(delta(z))*length(delta(t))))
        np.testing.assert_allclose(v["raw"],margins,atol=1e-11)
        for ids in (slice(10),np.r_[0,10:14]):
            a = readout(v,"raw",slice(1,5),ids,None)
            for key,values in (("margin",pairs(np.array(margins))),("target_cosine",np.array(cosines))):
                scores = values[ids,1:]
                self.assertAlmostEqual(a[key]["matched"],scores[0].mean())
                self.assertAlmostEqual(a[key]["shuffled"],scores[1:].mean())

    def test_low_rank(self):
        rng = np.random.default_rng(7)
        x,y = rng.normal(size=(2,4,10))
        y[1] = y[0]
        with self.assertRaises(ValueError):
            measure_maps(x,y,x,dict(raw=y),[np.arange(4)])

    def test_parts(self):
        np.testing.assert_array_equal(credit(np.array([-1.,0.,1e-11,1.])),[0.,.5,.5,1.])
        np.testing.assert_array_equal(np.sort(np.concatenate(folds(768))),np.arange(768))
        self.assertEqual(coefficient(np.array([[0,2.,4.],[1,2.,6.]])),.4)

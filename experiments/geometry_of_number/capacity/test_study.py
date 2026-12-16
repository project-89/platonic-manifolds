import unittest
import numpy as np

from ..living.run import encode
from ..universes import tables
from ..universes.probe import slopes
from . import study


class Capacity(unittest.TestCase):
    def test_blind_rank_and_ties(self):
        # The cue is the absolute minimum and must not be returned.
        response = np.array([-1., .2, .2, .3, .5])
        first, group, _ = study.read(response, 0, 2)
        self.assertEqual(first, -1)
        self.assertEqual(sorted(group), [1, 2])
        self.assertEqual(study.read(response, 0, 1)[1].tolist(), [-1])
        r = np.zeros((1, 5, 5))
        r[0, 0] = response
        grade = study.grade(r, [(0, 0)], np.array([[1, 2]]))
        self.assertEqual((grade["correct"], grade["ordered"]), (1, 0))
        r[0, 0, 1] = .1
        self.assertEqual(study.grade(r, [(0, 0)], np.array([[2, 1]]))["ordered"], 0)
        self.assertEqual(study.grade(r, [(0, 0)], np.array([[1, 2]]))["ordered"], 1)

    def test_schedule(self):
        for dev in (True, False):
            case = study.design(dev)
            w = case["seq"]
            h, length = w.shape
            batch = study.schedule(w, len(case["ids"]))
            np.testing.assert_array_equal(w[::2], w[1::2, ::-1])
            for i in range(h):
                self.assertEqual(len(set(w[i])), length)
                self.assertNotIn(case["ids"][0], w[i])
                singles = batch[:, h+length*i:h+length*(i+1)]
                np.testing.assert_array_equal(singles.sum(axis=1), batch[:, i])
                np.testing.assert_array_equal(singles.sum(axis=2), study.WRITE*np.eye(length))
            self.assertFalse(batch[:, -1].any())

    def test_development_only(self):
        raw = study.simulate()
        score = study.evaluate(raw)
        encode(score)
        with self.assertRaises(ValueError):
            study.summarize(raw)
        self.assertEqual(score["loads"]["1"]["live"]["correct"], 24)
        for item in score["loads"].values():
            self.assertEqual(item["frozen"]["ties"], item["live"]["questions"])
            self.assertEqual(item["live"], item["restore"])
        fine = study.simulate(refine=2)
        for key in ("live_k", "live_x", "live_velocity"):
            np.testing.assert_allclose(raw[key], fine[key], atol=1e-5, rtol=0.)
        k = raw["live_k"][-1, -1]
        before = k.copy()
        reverse = slopes(tables.incidence(raw["table"]), np.zeros((len(k), 8)), k[::-1])
        np.testing.assert_array_equal(before, k)
        np.testing.assert_allclose(reverse[:, ::-1], raw["live_velocity"][:, -1],
                                   atol=1e-12, rtol=0.)

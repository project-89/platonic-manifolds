"""Small hypothetical rows only. No member of the evaluation panel is opened."""
import unittest
import numpy as np

from . import observer, pulse, score


class ObserverTests(unittest.TestCase):
    def test_either_orientation(self):
        fields = np.array([[-.4, .5], [.5, -.4], [-.4, .5], [-.1, .1],
                           [-.3, .6], [0., 0.]])[None, None]
        use = np.array([[[0, 1, 1, 1, 1, 1]]], dtype=bool)
        answer = observer.response(fields, np.array([0]), use)
        np.testing.assert_array_equal(answer["match"][0, 0], [0, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(answer["contrast"][0, 0], [0, 1, 1, 0, 1, 0])

    def test_reuse_and_scoring(self):
        toy = np.array([[a, 1-a, b, b, 0, 0] for a in range(2) for b in range(2)], np.int8)
        # Reuse the same graph in two cases. Only one history permits its separator.
        plan = dict(ready=True, target=np.array([0, 0]), laws=np.stack([toy]*3),
                    active=np.ones((2, 3, 4), bool),
                    degree=np.array([[-1, 5, 5, 0, 0, 0], [-1, -1, 5, 0, 0, 0]]))
        indices, groups = observer.probes({0: plan})
        self.assertEqual(len(groups[4]["laws"]), 1)
        trace = {4: {name: pulse.simulate(**groups[4], eta=e, refine=r)
                     for name, e, r in [("live", 1, 1), ("fine", 1, 2), ("frozen", 0, 1)]}}
        score.numerical(trace)
        choices = observer.decide(plan, indices[0], trace)
        expected = np.zeros((2, 3, 6), bool)
        expected[0, :, 1] = True
        for k in ["exact", "live_match", "frozen_match", "live_contrast"]:
            np.testing.assert_array_equal(choices[k], expected)
        raw = np.broadcast_to(toy, (2, 3, 4, 6))
        oracle = dict(separators=expected, goals=raw[..., 0], replies=raw)
        scores = score.evaluate(plan, choices, oracle)["tags"]["scores"]
        self.assertEqual(scores["live_match"]["correct"], 4)
        self.assertEqual(scores["live_match"]["abstained"], 4)
        self.assertEqual(scores["popular"]["correct"], 2)
        self.assertEqual(scores["popular"]["unnecessary"], 1)
        self.assertAlmostEqual(scores["uniform"]["correct"], 0.8)

    def test_unbalanced_cannot_guarantee(self):
        synthetic = np.array([[0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
                              [1, 1, 0, 0, 0, 0]], bool)
        phases = pulse.simulate(synthetic[None], [0], 1)["profiles"][-1]
        r = observer.response(phases[:, None], np.array([0]),
                              np.array([[[False, True, False, False, False, False]]]))
        self.assertFalse(r["match"].any())
        self.assertTrue(r["contrast"].any())

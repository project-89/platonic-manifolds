"""Hand checks and a distinct development tree. No assessment inputs."""
import json
import unittest

from .panels import FIXTURE, base, trial
from .reader import ABSENT, UNASKED, decide, plans, simple
from .run import encode
from .score import invariant, rescore, summary


class TestSquare(unittest.TestCase):
    def setUp(self):
        self.rows = base("tree")[1]
        self.actions, self.models = plans(self.rows)

    def test_visible(self):
        self.assertEqual(self.actions["target"], [0, 1, 3, 7])
        self.assertEqual(self.actions["nonoutput"], simple(self.rows))
        self.assertEqual(len(self.models), 13)
        self.assertEqual(len(self.actions["pair"]), 6)
        self.assertEqual(len(self.actions["operand"]), 22)

    def test_absence_is_evidence(self):
        d = decide(self.models, 0, ABSENT)
        self.assertIsNone(d["family"])
        self.assertEqual(d["packings"], 6)
        self.assertEqual(decide(self.models, None, UNASKED)["packings"], 12)
        self.assertEqual(decide(self.models, 2, ABSENT)["packings"], 10)
        self.assertEqual(decide(self.models, 14, ABSENT)["packings"], 12)

    def test_positive_singleton(self):
        d = decide(self.models, 0, 1)
        self.assertEqual(d["family"], "packed")
        self.assertEqual(d["certain"], [0])
        self.assertIsNone(d["units"])
        self.assertEqual((d["packings"], d["possible_sets"]), (2, 2))

    def test_positive_pair(self):
        d = decide(self.models, 2, 11)
        self.assertEqual(d["units"], [0, 1])
        self.assertEqual((d["packings"], d["possible_sets"]), (2, 1))

    def test_conflict(self):
        with self.assertRaises(ValueError):
            decide(self.models, 0, 0)
        with self.assertRaises(ValueError):
            plans(self.rows + [[0, 0, 1]])

    def test_equivariance(self):
        p = trial(FIXTURE)
        self.assertEqual(invariant(p), invariant(trial(("tree", 417998))))
        a, _ = plans([[b, a, c] for a, b, c in reversed(p["visible"])])
        self.assertEqual(a, p["actions"])

    def test_development_replay(self):
        blob = encode(trial(FIXTURE), True)
        self.assertEqual(blob, encode(trial(FIXTURE), True))
        scores = rescore(FIXTURE, json.loads(blob))
        results = summary([("tree", scores)])
        self.assertTrue(results["zero_wrong"])
        t = results["rates"]["target"]
        self.assertEqual(t["balanced_family_correct"], "1/4")
        self.assertEqual(t["packed"]["forced_wrong"], "1/2")
        self.assertEqual(results["rates"]["pair"]["packed"]["set_correct"], "1/6")
        self.assertEqual(results["rates"]["uniform"]["packed"]["family_correct"], "1/5")


if __name__ == "__main__":
    unittest.main()

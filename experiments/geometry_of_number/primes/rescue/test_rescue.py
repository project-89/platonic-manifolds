"""Hand examples and one disjoint development box. No assessment masks or draws."""
import gzip
import json
import unittest

import numpy as np

from ...living.worlds import incidence
from ..robustness.measure import ARMS, observe, sample, signals
from .policy import issue, score, violations
from .run import serialize, unpack
from .score import rescore
from .worlds import FIXTURE, fingerprint, register, world


class TestPolicies(unittest.TestCase):
    def setUp(self):
        self.key = np.array([[0, 1], [1, 0], [1, 1]])
        self.rows = np.array([[0, 1, 2]])
        self.pred = dict(axes=[0, 1], counts=[[1, 0], [0, 1], [-1, -1]],
                         coef=[[1., 0.], [0., 1.], [1.1, .98]], violations=0)

    def test_rescues_blank_and_preserves_other_rows(self):
        scores = score(self.pred, self.rows, self.key)["policies"]
        self.assertEqual(scores["guard"]["row_hits"], 2)
        self.assertEqual(scores["guard"]["abstain"], 1)
        self.assertEqual(scores["rescue"]["correct"], 1)
        self.assertEqual(scores["check"], scores["round"])

    def test_inconsistent_and_negative(self):
        self.pred.update(coef=[[1., 0.], [0., 1.], [-1., -1.]], violations=1)
        scores = score(self.pred, self.rows, self.key)["policies"]
        self.assertEqual(scores["round"]["wrong"], 1)
        self.assertEqual(scores["round"]["row_wrong"], 1)
        self.assertEqual(scores["rescue"], scores["guard"])
        self.assertEqual(scores["check"]["row_abstain"], 3)
        self.assertEqual(violations([[1], [2], [3]], [[0, 0, 1]]), 0)

    def test_same_observation_incompatible_inventories(self):
        # A*B=C can equally be a single generator's first three powers.
        powers = np.arange(1, 4)[:, None]
        self.assertEqual(violations(powers.tolist(), self.rows), 0)
        scores = score(self.pred, self.rows, powers)["policies"]
        self.assertEqual(scores["rescue"]["wrong"], 1)
        self.assertEqual(scores["rescue"]["row_wrong"], 3)
        self.assertEqual(scores["guard"]["row_wrong"], 2)

    def test_guarded_answer_is_never_retracted(self):
        self.pred["counts"][-1] = [2, 1]
        self.pred["coef"][-1] = [2., 1.]
        bad, out = issue(self.pred, self.rows)
        self.assertEqual(bad, 1)
        self.assertIsNone(out["check"])
        self.assertEqual(out["guard"], out["rescue"])

    def test_no_solution_and_no_credit(self):
        pred = observe(np.zeros((3, 3)))
        pred["violations"] = None
        for result in score(pred, self.rows, self.key)["policies"].values():
            self.assertEqual(result["row_abstain"], 3)
            self.assertEqual(result["correct"], 0)
            self.assertEqual(result["wrong"], 0)

    def test_mask_relabel(self):
        perm = np.array([1, 2, 0])
        self.assertEqual(fingerprint(self.key, self.rows),
                         fingerprint(self.key[perm], np.argsort(perm)[self.rows[:, [1, 0, 2]]]))
        seen = set()
        data = world(FIXTURE)
        register(data, seen)
        with self.assertRaises(ValueError):
            register(data, seen)

    def test_smoke_and_isolation(self):
        data = world(FIXTURE)
        traces, readings = serialize(FIXTURE, data)
        raw = unpack(traces)
        answers = json.loads(gzip.decompress(readings))
        rows, panel = rescore(FIXTURE, data, raw, answers)
        self.assertTrue(panel["health"]["valid"])
        self.assertEqual(len(rows), 9)
        matrices, _ = signals(raw)
        before = {a: m.copy() for a, m in matrices.items()}
        pair = raw["noise"][0]
        self.assertEqual(sample(matrices, pair, 90), sample(matrices, pair, 90, reversed(ARMS)))
        for arm in ARMS:
            np.testing.assert_array_equal(matrices[arm], before[arm])
        self.assertTrue(np.all(incidence(len(raw["key"]), raw["visible"]) @ raw["key"] == 0))
        raw["hidden"] = raw["visible"]
        with self.assertRaises(ValueError):
            rescore(FIXTURE, data, raw, answers)


if __name__ == "__main__":
    unittest.main()

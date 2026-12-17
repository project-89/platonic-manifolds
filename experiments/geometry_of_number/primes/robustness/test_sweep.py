"""Disjoint P1 smoke fixture and hand-built readings only."""
import gzip
import json
import unittest

import numpy as np

from .measure import ARMS, LEVELS, PATHS, errors, observe, panel, sample, signals
from .run import FIXTURE, pack, source
from .score import assess, crossing, grade


class TestSweep(unittest.TestCase):
    def test_invertible_and_silent(self):
        self.assertEqual(observe(np.zeros((3, 3)))["reason"], "silent")
        line = np.arange(1., 4.)
        projection = np.outer(line, line)/14
        answer = observe(.5*(projection+np.eye(3)))
        self.assertEqual(answer["axes"], [0])
        self.assertEqual(answer["counts"], [[1], [2], [3]])

    def test_errors_share_both_signs(self):
        M = np.eye(2)
        pair = np.stack([M, -M])
        result = sample({"a": M, "b": M}, pair, 100, ("a", "b"))
        self.assertEqual(result["predictions"]["a"], result["predictions"]["b"])
        self.assertAlmostEqual(result["perturbation"], .005)
        self.assertAlmostEqual(result["predictions"]["a"]["last"], 1.005)

    def test_first_breach_even_if_recovered(self):
        curve = [dict(level=i, n=10, scores={"live": dict(table=h)})
                 for i, h in enumerate([10, 9, 8, 10])]
        self.assertEqual(crossing(curve, "live", "table"), [1, 2])
        self.assertEqual(crossing(curve[:2], "live", "table"), [1, None])

    def test_abstention_and_error(self):
        key = np.array([[0, 1], [1, 0], [2, 1]])
        p = dict(rank=2, axes=[0, 1], coef=[[1, 0], [0, 1], [1.1, 2]],
                 counts=[[1, 0], [0, 1], [-1, -1]], relative=[0., 0., .06])
        g = grade(p, key)
        self.assertEqual((g["stage"], g["rejected_correct"], g["hits"]), ("fit", 1, 2))
        p["coef"][-1] = [1., 1.75]
        self.assertEqual(grade(p, key)["stage"], "both")
        p["coef"][-1] = [1., 1.]
        p["counts"][-1] = [1, 1]
        g = grade(p, key)
        self.assertEqual((g["stage"], g["wrong"]), ("half_boundary", 1))
        p["axes"] = [0, 2]
        self.assertEqual(grade(p, key)["hits"], 0)

    def test_fixed_inputs_and_arm_order(self):
        data = source(FIXTURE)
        matrices, _ = signals(data)
        before = {a: m.copy() for a, m in matrices.items()}
        pair = errors(FIXTURE[-1], 0, len(data["key"]))
        self.assertEqual(sample(matrices, pair, 50),
                         sample(matrices, pair, 50, reversed(ARMS)))
        for arm in ARMS:
            np.testing.assert_array_equal(before[arm], matrices[arm])
        self.assertFalse(np.array_equal(pair, errors(FIXTURE[-1], 1, len(data["key"]))))
        self.assertFalse(np.array_equal(pair, data["noise"][-1]))

    def test_one_stream(self):
        data = source(FIXTURE)
        coded = pack(panel(data, FIXTURE[-1]))
        raw = json.loads(gzip.decompress(coded))
        self.assertEqual(pack(raw), coded)
        rows = assess(FIXTURE, data, raw)
        self.assertEqual(len(rows), 1+PATHS*(len(LEVELS)-1))
        self.assertTrue(all(s["table"] for s in rows[0]["scores"].values()))
        raw["paths"][0]["normal"] = raw["paths"][1]["normal"]
        with self.assertRaises(ValueError):
            assess(FIXTURE, data, raw)


if __name__ == "__main__":
    unittest.main()

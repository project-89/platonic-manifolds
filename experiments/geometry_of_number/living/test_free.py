"""G1 free settlement development checks on a separate period and seed."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from . import free


class FreeValidation(unittest.TestCase):
    def test_table(self):
        raw = free._inputs(4, 7)
        self.assertEqual(raw["train"].shape, (9, 3))
        a, b, c = np.vstack((raw["train"], raw["held"])).T
        key = raw["key"]
        self.assertEqual(len(set(zip(a, b))), 10)
        np.testing.assert_array_equal((key[a] + key[b]) % 4, key[c])
        np.testing.assert_array_equal(key[raw["held"]], [1, 1, 2])
        self.assertEqual(free._count_completion(4, raw["train"]), raw["held"][2])
        train, shuffled = raw["train"], raw["shuffled"]
        np.testing.assert_array_equal(train[:, :2], shuffled[:, :2])
        np.testing.assert_array_equal(np.sort(train[:, 2]), np.sort(shuffled[:, 2]))
        self.assertTrue((train[:, 2] != shuffled[:, 2]).all())

    def test_choices(self):
        key = np.array([2, 3, 0, 1])
        x = np.pi * np.outer(np.arange(4), key) / 2
        np.testing.assert_array_equal(free._classify(x, key), np.arange(4))
        np.testing.assert_array_equal(free._choice(x, [3, 3]), [-1, 0, -1, 0])
        x[:, 0] += 0.02
        np.testing.assert_array_equal(free._classify(x, key), [-1] * 4)

    def test_short_dev_run(self):
        with patch.object(free, "DRAWS", 4), patch.object(free, "TIMES", np.array([0., .25])):
            raw = free.free_run(4, 7)
            summary = free.free_summary(raw)
            json.dumps(summary, allow_nan=False)
            self.assertTrue(summary["count_correct"])
            for arm, row in summary["arms"].items():
                self.assertEqual(sum(row[k] for k in ["full","short","collapse","unresolved"]), 4)
                self.assertEqual(row["hits"] + row["wrong"] + row["ties"], 4)
                self.assertGreaterEqual(row["min_capital_step"], -1e-10)
            np.testing.assert_array_equal(raw["fixed2_k"], 2.0)
            np.testing.assert_array_equal(raw["fixed1_k"], 1.0)
            self.assertFalse(np.all(raw["live_k"] == 1.0))


if __name__ == "__main__":
    unittest.main()

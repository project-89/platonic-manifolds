"""Disjoint toy decision problems. No assessment tables, identities or labels."""
import unittest

from .search import metrics, refine, search, split
from .study import canonical, follow, replies


class TestDepth(unittest.TestCase):
    def setUp(self):
        self.cols = {0: [0, 0, 1, 1], 1: [0, 1, 1, 1], 2: [0, 0, 0, 1]}

    def test_separate_depths(self):
        scores = metrics(search(self.cols, 3), 4)
        self.assertEqual(scores[0]["adaptive"], [4, 0])
        self.assertEqual(scores[1]["fixed"], [2, 1])  # separate objectives
        self.assertEqual(scores[2]["fixed"], [2, 2])
        self.assertEqual(scores[2]["adaptive"], [1, 4])
        self.assertEqual(scores[3]["fixed"], [1, 4])

    def test_equal_partitions(self):
        extended = self.cols | {3: ["x", "x", "y", "y"]}
        self.assertEqual(search(self.cols, 3), search(extended, 3))
        self.assertEqual(refine((3, 12), (5, 10)), (1, 2, 4, 8))

    def test_undistinguishable(self):
        out = metrics(search({0: [0, 0, 2], 1: [3, 3, 3]}, 3), 3)
        self.assertEqual(out[3]["adaptive"], [2, 1])
        self.assertEqual(out[3]["unresolved"], [3, 7])
        self.assertEqual(split([0, "ABSENT", 0]), (2, 5))

    def test_inventory_and_lookup(self):
        key = [[1, 0], [0, 1], [1, 1]]
        self.assertEqual(canonical(key), canonical([r[::-1] for r in key]))
        self.assertNotEqual(canonical(key), canonical([[0, 1], [0, 1], [1, 1]]))
        self.assertEqual(replies(key, [(0, 1), (2, 0)]), [2, "ABSENT"])
        self.assertEqual(replies([[2], [1]], [(1, 1), (0, 1)]), [0, "ABSENT"])

    def test_feedback(self):
        cols = {i: [1, 0] for i in range(4)}
        calls = []
        def ask(q):
            calls.append(q)
            return 1
        for mode, expect in [("fixed", [0, 1, 2]), ("adaptive", [0, 2, 1])]:
            calls.clear()
            trace = follow(range(4), mode, ask, cols, dict(enumerate(range(4))))
            self.assertEqual(calls, expect)
            self.assertEqual(trace[-1][-1], 1)


if __name__ == "__main__":
    unittest.main()

"""Hand examples and two development tree relabelings only."""
import gzip
import json
import unittest

from ..square.panels import base
from ..square.reader import ABSENT
from .run import serialize
from .search import candidates, optimize, read
from .study import FIXTURE, invariant, rescore, summarize, tickets, trial


class TestSecond(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = base("tree")[1]
        cls.pool = candidates(cls.rows)
        cls.plan = optimize(cls.rows)

    def test_two_misses(self):
        d = read(self.pool, 0, ABSENT, 1, ABSENT)
        self.assertEqual(len(d["kept"]), 3)
        self.assertIsNone(d["family"])
        self.assertIsNone(d["units"])
        self.assertIsNone(d["inventory"])

    def test_skip_return(self):
        redundant = read(self.pool, 0, 1, 1, ABSENT)
        self.assertEqual(redundant["family"], "packed")
        self.assertIsNone(redundant["units"])
        for b in (ABSENT, 7):
            d = read(self.pool, 0, 1, 3, b)
            self.assertIsNotNone(d["inventory"])
            self.assertEqual(d["units"], [0, 7 if b == ABSENT else 3])

    def test_set_without_inventory(self):
        d = read(self.pool, 0, ABSENT, 5, 8)
        self.assertEqual(d["units"], [1, 3])
        self.assertIsNone(d["inventory"])
        self.assertEqual(len(d["kept"]), 2)

    def test_conflict(self):
        with self.assertRaises(ValueError):
            read(self.pool, 0, 1, 1, 0)

    def test_fixed_is_blind(self):
        def forbidden(x):
            raise RuntimeError("access to first reply")
        pairs = list(tickets(self.plan["policies"]["fixed"], forbidden))
        self.assertEqual(len(pairs), 12)
        self.assertTrue(all(x != y and k == 12 for x, y, k in pairs))

    def test_simple_conditioning(self):
        skip = self.plan["policies"]["skip"]
        miss = list(tickets(skip, lambda x: ABSENT))
        self.assertEqual(len(miss), 12)
        hit = [(x, y) for x, y, _ in tickets(skip, lambda x: 1 if x == 0 else ABSENT)]
        self.assertNotIn((0, 1), hit)
        self.assertEqual(len(hit), 11)

    def test_all_objectives(self):
        for g, full, trees in (("inventory", (6, 8), 768), ("units", (6, 8), 1536),
                               ("family", (10, 10), 32928)):
            opt = self.plan["optimum"][g]
            self.assertEqual((opt["fixed"], opt["adaptive"]), full)
            self.assertEqual((opt["ordered_pairs"], opt["trees"]), (12, trees))

    def test_replay_and_relabel(self):
        blob = serialize(FIXTURE)
        self.assertEqual(blob, serialize(FIXTURE))
        panel = json.loads(gzip.decompress(blob))
        self.assertEqual(invariant(panel), invariant(trial(("tree", 517998))))
        scores = rescore(FIXTURE, panel)
        report = summarize([(scores, panel["search"]["optimum"])])
        self.assertTrue(report["zero_wrong"])
        self.assertEqual(report["min_packed_gain"], "1/6")
        self.assertEqual(report["rates"]["random"]["inventory"]["packed"]["correct"], "1/15")
        self.assertEqual(report["rates"]["adaptive"], report["rates"]["skip"])
        self.assertEqual(report["rates"]["fixed"], report["rates"]["two_roots"])


if __name__ == "__main__":
    unittest.main()

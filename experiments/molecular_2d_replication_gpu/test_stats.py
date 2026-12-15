"""Synthetic checks for the locked M2D-I5 stem family."""
import json
import math
import unittest

import numpy as np

if __package__:
    from .stats import CONTRASTS, clustered, decisions, summarize
else:
    from stats import CONTRASTS, clustered, decisions, summarize


class StatsTests(unittest.TestCase):
    def test_unequal_stems(self):
        groups = np.array([0, 0, 1])
        result = clustered(np.array([1., 1., 0.]), groups)
        # Centered sums are +2/3 and -2/3. With one df, t is Cauchy.
        self.assertEqual(result["df"], 1)
        self.assertAlmostEqual(result["se"], 4/9)
        self.assertAlmostEqual(result["p"], .5 - math.atan(1.5) / math.pi)
        tied = clustered(np.array([0., 2/3, 1/3]), groups)
        self.assertEqual(tied, dict(se=0., df=1, p=1.))

    def test_family_and_decisions(self):
        rows = [dict(endpoint=e, control=c, p=.001) for _, e, _, c in CONTRASTS]
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(decisions(rows).values()))
        self.assertTrue(all(row["p_holm"] == .012 for row in rows))
        for row in rows:
            if row["control"] in {"fp", "gaussian"}:
                row["p"] = .018
        self.assertEqual(decisions(rows), dict(state_7=True, residual_7=True,
                         living_state_7=False, raw_name_14=True,
                         combined_beats_direct_baselines_14=False, zeronn_name_14=False))
        self.assertAlmostEqual(rows[-1]["p_holm"], .054)
        for row in rows:
            row["p"] = .06 if row["control"].endswith("_shuffle") else .001
        self.assertFalse(any(decisions(rows).values()))

    def test_paired_intervals_and_strata(self):
        panel = dict(triples=[dict(kind=k, label=l) for k, l in
                              [("stem", "a"), ("atc", "b"), ("stem", "c"), ("stem", "a")]])
        models = {"7": {}, "14": {}}
        for size, endpoint, arm, control in CONTRASTS:
            pair = models[size].setdefault(endpoint, {})
            pair[arm] = np.array([1., 0., .5, .5])
            pair[control] = np.array([.5, 1., 0., 0.])
        result = summarize(panel, models)
        json.dumps(result, allow_nan=False)
        stem, atc = (result["strata"][k] for k in ("stem", "atc"))
        self.assertEqual((stem["n"], stem["groups"]), (3, 2))
        for row in stem["contrasts"]:
            self.assertEqual((row["mean"], row["low"], row["high"]), (.5, .5, .5))
            self.assertEqual(row["p_holm"], 1.)
        for row in atc["contrasts"]:
            self.assertEqual(row["mean"], -1.)
            self.assertNotIn("p", row)


if __name__ == "__main__":
    unittest.main()

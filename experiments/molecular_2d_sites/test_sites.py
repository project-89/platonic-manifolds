"""Offline regression tests for I2 selection and causal controls."""
import itertools
import unittest

import numpy as np

from .analysis import choices, combined, panel
from .panel import DEPTHS, ORDER, SITES, WIDTH, cut, inputs, span
from .maps import controls


def fake(credit, names):
    # One token per answer. A win prefers A for donor A and B for donor B.
    lp = np.full((len(names), len(credit[0]), 2, 2, 1), -2.)
    for i, row in enumerate(credit):
        d = np.array(row)*2-1
        lp[i,:,0,0,0] += d
        lp[i,:,1,1,0] += d
    return dict(arms=np.array(names), lengths=np.ones((lp.shape[1],2),int), token_logp=lp)


class Sites(unittest.TestCase):
    def test_pair_seals(self):
        cohort = panel()
        rows, phrases = inputs()
        groups = set()
        labels = {}
        for stage, pairs in cohort["stages"].items():
            labels[stage] = set()
            for a, b in pairs:
                self.assertEqual(rows[a]["object"], rows[b]["object"])
                self.assertNotEqual(phrases[a], phrases[b])
                for i in (a, b):
                    group = rows[i]["cluster_id"]
                    self.assertNotIn(group, groups)
                    groups.add(group)
                    labels[stage].add(phrases[i][0].casefold())
        self.assertTrue(labels["calibration"].isdisjoint(labels["validation"]))
        test = np.ravel(cohort["stages"]["transfer"])
        self.assertTrue({rows[i]["cluster_id"] for i in test}.isdisjoint(
            rows[i]["cluster_id"] for i in cohort["train"]))

    def test_matched_control(self):
        cohort = panel()
        pairs = np.array(cohort["stages"]["transfer"])
        ctrl = controls(cohort["train"], pairs)
        self.assertFalse(np.any(ctrl["shuffle"] == np.arange(768)))
        self.assertCountEqual(ctrl["random_donor"].ravel(), pairs.ravel())
        self.assertFalse((ctrl["random_donor"][:,:,None] == pairs[:,None,:]).any())

    def test_cuts(self):
        self.assertEqual([[cut(t,d) for d in DEPTHS] for t in ORDER],
                         [[8,16,24],[7,14,21],[7,13,20]])
        for start in (2,3):
            self.assertEqual(span(start,16,"span"), (start,start+WIDTH))
            self.assertEqual(span(start,16,"subject"), (start+WIDTH-1,start+WIDTH))
            self.assertEqual(span(start,16,"colon"), (15,16))

    def test_shared_null_and_frozen_winner(self):
        for depths in itertools.product(DEPTHS, repeat=3):
            sites = dict(zip(SITES, [s+"_"+d for s,d in zip(SITES,depths)]))
            for winner in sites.values():
                cal = dict(winner=winner, sites=sites)
                specs = choices("validation",cal)
                self.assertEqual(specs[0], winner)
                self.assertCountEqual(specs, sites.values())
                self.assertEqual(choices("transfer",cal), [winner])

    def test_no_runner_up_rescue(self):
        n = 60
        labels = ["a"]*n
        shared, win = [.5]*n, [1]*n
        initial = choices("calibration",None)
        d = fake([win]*9+[shared,shared,win], initial+["shared","unpatched","named"])
        cal = combined([d]*3, labels, "calibration", None)
        self.assertEqual(cal["winner"],"subject_early")
        names = choices("validation",cal)+["shared","unpatched","named"]
        for hits, allowed in ((44,False),(45,True)):
            picked = [1]*hits + [0]*(n-hits)
            d = fake([picked,win,win,shared,shared,win], names)
            result = combined([d]*3,labels,"validation",cal)
            self.assertEqual(result["site_pass"],allowed)


if __name__ == "__main__":
    unittest.main()

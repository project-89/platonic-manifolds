"""Small analytic fixtures for response scoring and its per-group vetoes."""

import unittest

import numpy as np

from .response_atlas import ARMS, GROUPS, METHODS
from .response_score import PRIMARY, score


def fixture():
    labels, folds = {}, {}
    for group, n in zip(GROUPS, [5, 5, 10, 5], strict=True):
        for i in range(n):
            labels[f"{group}/{i}"] = dict(group=group, k=float(i % 5 + 1), stress=0.)
    for group in GROUPS:
        test = [i for i, x in labels.items() if x["group"] == group]
        train = [i for i in labels if i not in test]
        arms = {}
        for arm in ARMS:
            weights = {m: np.full((len(test), len(train)), 1/len(train)).tolist() for m in METHODS}
            arms[arm] = dict(weights=weights, steps=5, stop="max_steps", converged=False,
                             pr=2., gradient=.1, caps=dict.fromkeys(METHODS, 0))
        arms["response"]["weights"]["live"] = np.eye(len(train))[np.arange(len(test)) % 5].tolist()
        folds[group] = dict(train=train, test=test, arms=arms)
    return folds, labels


class ResponseScoreTests(unittest.TestCase):
    def test_controls_caps_and_margin(self):
        folds, labels = fixture()
        result = score(folds, labels)
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["outside"], 0)
        self.assertEqual(result["overall"][PRIMARY], dict(size=11., agreement=22., mse=0., rmse=0.))
        self.assertAlmostEqual(result["groups"]["HCN"]["incremental"]["live"], 2**.5)
        self.assertAlmostEqual(result["groups"]["HCN"]["tv"]["static/live"], 14/15)
        caps = folds["FHF"]["arms"]["base"]["caps"]
        caps["fixed"] = 1
        self.assertEqual(score(folds, labels)["verdict"], "HONEST NULL")
        caps["fixed"] = 0
        for row in labels.values():
            if row["group"] == "N2O":
                row["stress"] = row["k"] + .0001
        self.assertEqual(score(folds, labels)["verdict"], "HONEST NULL")

    def test_reference_only_and_out_of_range(self):
        folds, labels = fixture()
        before = score(folds, labels)["groups"]["HCN"]
        for row in labels.values():
            if row["group"] == "HCN":
                row["k"] = -2.
        result = score(folds, labels)
        hcn = result["groups"]["HCN"]
        self.assertEqual(before["predictions"], hcn["predictions"])
        self.assertEqual(hcn["reference_range"], [1., 5.])
        self.assertEqual(hcn["outside"], 10)
        self.assertEqual(hcn["convex_floor_rmse"], 3.)
        self.assertAlmostEqual(result["overall"]["zero"]["rmse"], ((3*11 + 4)/4)**.5)

    def test_split_and_votes(self):
        folds, labels = fixture()
        row = folds["HCN"]
        row["train"][0], row["test"][0] = row["test"][0], row["train"][0]
        with self.assertRaises(ValueError):
            score(folds, labels)
        folds, labels = fixture()
        w = folds["FHF"]["arms"]["base"]["weights"]["direct"][0]
        w[0], w[1] = -.1, .2
        with self.assertRaises(ValueError):
            score(folds, labels)
        w[0] = .1
        with self.assertRaises(ValueError):
            score(folds, labels)

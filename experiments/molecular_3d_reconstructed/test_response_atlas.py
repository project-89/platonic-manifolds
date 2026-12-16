"""Synthetic checks for the label-free molecular response atlas."""

from functools import partial
import json
import unittest
from unittest.mock import patch

import numpy as np

from . import response_atlas as atlas
from .readout import concentration, continuous_weights


def frames():
    rng = np.random.default_rng(131)
    return [dict(id=f"{i}/{j}", group=g, base=rng.normal(size=15).tolist(),
                 static=rng.normal(size=3).tolist(), stretch=rng.normal(size=3).tolist())
            for i, g in enumerate(("CO2", "N2O", "HCN", "HCN", "FHF")) for j in range(5)]


class ResponseAtlasTests(unittest.TestCase):
    def test_split_and_input_rejections(self):
        for changes in ({"target": 0.}, {"group": "N2O"}, {"id": "1/0"},
                        {"stretch": [1., 2., np.inf]}, {"static": [1., 2.]}):
            rows = frames()
            rows[0].update(changes)
            with self.assertRaises(ValueError):
                atlas.measure(rows)

    def test_scales_and_channel_reduction(self):
        rows = frames()
        data = atlas.inputs(rows)
        np.testing.assert_array_equal(data["base"][..., -3:], 0.)
        for arm, values in data.items():
            np.testing.assert_array_equal(values[:, 0], values[:, 1])
            kernel, _, direct, scale = atlas.native.affinity(values[5:], values[:5])
            x = values[:, 0]
            std = x[5:].std(0)
            std[std < 1e-12] = 1.
            np.testing.assert_allclose(scale, std)
            delta = (x[:5, None] - x[None, 5:]) / std
            np.testing.assert_allclose(direct, 1 / (1 + (delta**2).mean(-1)))
            changed = atlas.native.affinity(values[5:], 2*values[:5])
            np.testing.assert_array_equal(kernel, changed[0])
            np.testing.assert_array_equal(scale, changed[-1])

    def test_folds_reversal_and_vote_audit(self):
        rows = frames()
        with patch.object(atlas, "solve", partial(atlas.solve, budget=4)):
            folds = atlas.measure(rows)
            replay = atlas.measure(rows, reverse=True)
        self.assertEqual(json.dumps(folds, allow_nan=False), json.dumps(replay, allow_nan=False))
        self.assertEqual(tuple(folds), atlas.GROUPS)
        for group, fold in folds.items():
            self.assertEqual(fold["test"], [r["id"] for r in rows if r["group"] == group])
            self.assertEqual(fold["train"], [r["id"] for r in rows if r["group"] != group])
            p = np.array(fold["permutation"])
            self.assertTrue(np.all(p != np.arange(len(p))))
            np.testing.assert_array_equal(np.sort(p), np.arange(len(fold["train"])))
            self.assertEqual(tuple(fold["arms"]), atlas.ARMS)
            for arm in fold["arms"].values():
                self.assertEqual(tuple(arm["weights"]), atlas.METHODS)
                for method in atlas.METHODS:
                    w, _, cap = continuous_weights(np.array(arm["similarity"][method]))
                    np.testing.assert_array_equal(arm["weights"][method], w)
                    self.assertFalse(cap.any())
                    np.testing.assert_allclose(concentration(w), 10.)
                self.assertNotEqual(arm["weights"]["live"], arm["weights"]["fixed"])
                self.assertNotEqual(arm["weights"]["live"], arm["weights"]["shuffled"])

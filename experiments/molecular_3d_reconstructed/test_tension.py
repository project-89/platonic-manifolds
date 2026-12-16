"""Synthetic checks of the new blind split, query isolation and paired forecasts."""

from functools import partial
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import tension_atlas as ta
from .native_run import encode


def fake():
    rng = np.random.default_rng(341)
    return dict(obs=[dict(base=rng.normal(size=15).tolist(), static=rng.normal(size=3).tolist(),
                          stretch=rng.normal(size=3).tolist()) for _ in range(41)],
                tensions={s: rng.normal(size=41).tolist() for s in ta.LEVELS},
                labels={s: rng.normal(size=25).tolist() for s in ta.LEVELS},
                longitudinal=rng.normal(size=25).tolist())


class Tension(TestCase):
    def test_split(self):
        ref, queries = ta.cases(), ta.fresh_cases()
        self.assertEqual(len(ta.seals(ref, queries)["test"]), 16)
        self.assertEqual([sum(c["Z"])-c["charge"] for c in queries], [22]*12+[14]*4)
        for c in (dict(queries[0], Z=[6, 8, 8]), queries[-1]):
            with self.assertRaises(ValueError):
                ta.seals(ref, [c]+queries[1:])

    def test_isolation(self):
        view = fake()
        obs, t = view["obs"], view["tensions"]["large"]
        snapshot = ta.arm_data(obs, t, "static")
        aug = ta.arm_data(obs, t, "response")
        orig = ta.arm_data(obs, t, "original")
        np.testing.assert_array_equal(aug[..., :-1], orig)
        obs[-1]["stretch"] = [1., 2., 3.]
        np.testing.assert_array_equal(ta.arm_data(obs, t, "static"), snapshot)
        self.assertFalse(np.array_equal(ta.arm_data(obs, t, "response"), aug))
        t[-1] = -1e4
        changed = ta.arm_data(obs, t, "static")
        np.testing.assert_array_equal(snapshot[:-1], changed[:-1])
        np.testing.assert_array_equal(snapshot[-1, :, :-1], changed[-1, :, :-1])

    def test_replay(self):
        view = fake()
        with patch.object(ta, "solve", partial(ta.solve, budget=5)):
            maps = ta.fit(view)
            replay = ta.fit(view, reverse=True)
        self.assertEqual(encode(maps), encode(replay))
        pred = ta.blind(view, maps)
        frozen = encode(pred)
        for y in (-1., 2.):
            labels = {k: [y]*16 for k in ("large", "small", "fixed_length", "along")}
            scores = ta.assess(view, pred, labels)
            self.assertEqual(scores["large"]["settling"], "HONEST NULL")
            self.assertEqual(encode(pred), frozen)
        view["labels"]["large"][0] += 1.
        updated = ta.blind(view, maps)
        self.assertEqual(pred["along"], updated["along"])
        self.assertEqual(pred["small"], updated["small"])
        self.assertNotEqual(pred["large"], updated["large"])

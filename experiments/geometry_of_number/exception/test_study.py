"""Off-grid fixtures only. Keep evaluation histories sealed."""
import unittest
import numpy as np

from ..unknown_rules import chain
from . import memory, reader, score, world


class TestSearch(unittest.TestCase):
    def test_cancellation(self):
        q = np.array([[.05, .5, .85]])
        direction = np.arccos(1-2*q)
        x, k = memory.advance(np.ones_like(q), 1, 8, 1-2*q)
        np.testing.assert_array_equal(x, 0.)
        np.testing.assert_array_equal(k*(np.sin(direction-x)+np.sin(-direction-x)), 0.)
        self.assertTrue((np.diff(k) < 0).all())
        probe, _ = memory.advance(k, 1, 8)
        self.assertTrue((np.diff(probe) < 0).all())

    def test_conditional_questions(self):
        readings, _ = chain.readings({m: chain.simulate(6, *a) for m, a in chain.MODES.items()})
        for arm in (0, 1):
            key = world.histories(arm, 3, 19)
            view = reader.infer(key["examples"], readings)
            runs = {m: memory.simulate(view["q"], *a) for m, a in memory.MODES.items()}
            checks = {m: memory.balance(view["q"], runs[m], *a) for m, a in memory.MODES.items()}
            memory.check(runs, checks)
            plans = reader.plan(view, runs)
            options = score.open_world(key, view)
            logs = {m: score.ask(view["unseen"], a, options) for m, a in plans.items()}
            result = score.verdict(arm, options, plans, logs)
            for log in logs.values():
                np.testing.assert_array_equal(log["stop"].sum(axis=1), 135)
                np.testing.assert_array_equal(log["replies"][:, -1], 1)
                np.testing.assert_array_equal((log["replies"][:, :-1] == 0).sum(axis=2), 1)
                np.testing.assert_array_equal((log["replies"] >= 0).sum(axis=2), log["stop"])
            self.assertEqual(result["policies"]["live"]["matched_abstentions"],
                             [3*(16-i) for i in range(15)]+[0])
            if not arm:
                np.testing.assert_allclose(options["posterior"], 1/15)
            else:
                ordered = np.take_along_axis(options["posterior"], plans["local"], axis=1)
                self.assertTrue((np.diff(ordered, axis=1) <= 1e-12).all())

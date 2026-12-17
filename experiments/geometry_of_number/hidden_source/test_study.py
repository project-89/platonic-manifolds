"""Off-grid fixtures only. No evaluation seeds."""
import unittest
import numpy as np

from ..unknown_rules import chain
from . import reader, reference, run, world


class TestHiddenSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readings, cls.checks = chain.readings(
            {m: chain.simulate(6, *a) for m, a in chain.MODES.items()})

    def test_path_likelihood(self):
        examples = world.histories(2, 723)["examples"]
        view = reader.infer(examples, self.readings)
        ref = reference.exact(view, reader.keys(len(examples))["tie"])
        # Directly remove each candidate and multiply the observed probabilities.
        first = view["addresses"][0]
        table = chain.inputs(6)
        for s, slope in enumerate((-1, 1, 0)):
            for j, hole in enumerate(view["unseen"][0]):
                pool = set(np.flatnonzero(view["valid"][0]))-{hole}
                path = 1/len(pool)
                for a, b in zip(first, first[1:]):
                    pool.remove(a)
                    mass = {y: 4.**(slope*int((table[y] != table[a]).sum())) for y in pool}
                    path *= mass[b]/sum(mass.values())
                self.assertAlmostEqual(np.log(path), ref["logp"][0, s, j], places=11)
        np.testing.assert_allclose(ref["marginal"].sum(axis=1), 1)
        np.testing.assert_allclose(ref["source_mass"].sum(axis=1), 1)

    def test_ambiguous_source(self):
        # Equally plausible opposite preferences. Knowing which matters.
        weights = np.ones((1, 3, 15))
        weights[0, 0, 0] = weights[0, 1, -1] = 8
        price = reference.information(dict(logp=np.log(weights)))
        self.assertAlmostEqual(price["gap"][0], 7/59)
        weights[0, 1] = weights[0, 0]
        self.assertAlmostEqual(reference.information(dict(logp=np.log(weights)))["gap"][0], 0)

    def test_paid_answers(self):
        def record(name, fn, *args):
            arrays = fn(*args)
            self.assertTrue(all(np.isfinite(v).all() for v in arrays.values()))
            if name.startswith("ask_"):
                np.testing.assert_array_equal(arrays["stop"].sum(axis=1), 135)
                np.testing.assert_array_equal((arrays["replies"] >= 0).sum(axis=2), arrays["stop"])
                np.testing.assert_array_equal(arrays["replies"][:, -1], 1)
            return arrays
        key = world.histories(5, 512)
        plans, labels, view, ref, health = run.experiment(key["examples"], self.readings, record)
        worlds = world.open_key(key, view, ref)
        report = run.evaluate(worlds, plans, labels, view, ref, health, self.checks, record)
        self.assertEqual(report["histories"], 15)
        np.testing.assert_array_equal(labels["frozen"], 2)
        self.assertTrue(all(abs(p["uniform"]["conditional"]-8) < 1e-10
                            for p in report["policies"].values()))

    def test_weaker_kernel(self):
        key = world.histories(3, 897, 1.5)
        view = reader.infer(key["examples"], self.readings)
        tie = reader.keys(9)["tie"]
        benchmark = reference.exact(view, tie, 1.5)
        worlds = world.open_key(key, view, benchmark, 1.5)
        np.testing.assert_allclose(worlds["posterior"].sum(axis=1), 1)
        self.assertFalse(np.allclose(benchmark["marginal"], reference.exact(view, tie)["marginal"]))

"""Development fixtures only. No assessment mask or seed is instantiated here."""
import unittest

import numpy as np

from ..living.study import evolve
from ..living.worlds import incidence
from .boxes import FIXTURE, check_plan, pairs, partition
from .reader import decode, read
from .run import pack, unpack
from .score import grade, rescore, trial


class TestCone(unittest.TestCase):
    def test_mixed_axes_and_powers(self):
        # The shortest row on an extreme ray is the remaining unit, even after shear.
        key = np.array([[0, 3], [2, 0], [1, 0], [0, 1], [1, 2], [2, 2]])
        result = decode(key @ np.array([[.5, .25], [-.5, .5]]), 2)
        self.assertEqual(result["axes"], [2, 3])
        self.assertEqual(result["rays"], [0, 1, 2, 3])
        np.testing.assert_array_equal(result["counts"], key)
        self.assertTrue(grade(key[:, ::-1], result, set())["table"])
        result["counts"][-2] = [2, 1]
        self.assertEqual(grade(key, result, set())["rows"], 5)
        self.assertFalse(grade(key, result, set())["table"])

    def test_ambiguous_scale_and_silence(self):
        self.assertEqual(decode(np.array([[1.], [1.04]]), 1)["reason"], "ambiguous scale")
        self.assertEqual(read(np.zeros((3, 3)))["reason"], "silent")

    def test_noisy_partial_abstention(self):
        signal = np.array([[1., 0], [0, 1.], [1., 1.35]])
        ans = decode(signal, 2)
        self.assertEqual(ans["reason"], "rounding")
        np.testing.assert_array_equal(ans["counts"][2], [-1, -1])

    def test_invertible_transient(self):
        x = np.arange(1., 4.)
        P = np.outer(x, x)/(x@x)
        transient = P + .6*(np.eye(3)-P)
        self.assertEqual(read(transient, False)["axes"], [0, 1, 2])
        self.assertEqual(read(transient)["axes"], [0])
        np.testing.assert_array_equal(read(transient)["counts"][:, 0], x)

    def test_wrong_primitive_fails_every_row(self):
        key = np.array([[1, 0], [0, 1], [1, 1]])
        stats = grade(key, read(np.eye(3)), {2})
        self.assertEqual(stats["rows"], 0)
        self.assertEqual(stats["decoys"], 1)
        self.assertFalse(stats["primitive"])


class TestInstrument(unittest.TestCase):
    def test_isolation_and_relabeling(self):
        rows = np.array([[0, 0, 1], [0, 1, 2]])
        B = incidence(3, rows)
        np.testing.assert_array_equal(B[0], [2, -1, 0])
        x, k = .02*np.eye(3), np.ones((3, 2))
        live = evolve(B, x, k, [0., .25])
        fixed = evolve(B, x, k, [0., .25], eta=0.)
        again = evolve(B, x, k, [0., .25])
        np.testing.assert_array_equal(fixed["k"][-1], k)
        self.assertTrue((live["k"][-1] > k).all())
        self.assertGreater(float(np.ptp(live["k"][-1])), 1e-9)
        for name in live:
            np.testing.assert_array_equal(live[name], again[name])
        perm = np.array([1, 2, 0])
        swapped = evolve(incidence(3, perm[rows[::-1, :]]), x, k, [0., .25])
        np.testing.assert_allclose(swapped["x"][-1][perm][:, perm], live["x"][-1], atol=1e-12)

    def test_roles_and_partitions(self):
        check_plan()
        world = partition(*FIXTURE)
        left, right = world["visible"], world["hidden"]
        self.assertFalse(pairs(left) & pairs(right))
        self.assertEqual(pairs(left), pairs(left[:, [1, 0, 2]]))
        self.assertFalse(np.shares_memory(left, right))
        for a, b, c in np.vstack([left, right]):
            np.testing.assert_array_equal(world["key"][a]+world["key"][b], world["key"][c])

    def test_one_stream(self):
        data = pack(trial(FIXTURE))
        raw = unpack(data)
        self.assertEqual(data, pack(raw))
        row = rescore(FIXTURE, raw)
        self.assertTrue(row["health"]["valid"])
        self.assertLess(row["diagnostics"]["conserved_gap"], 1e-12)
        self.assertGreater(row["diagnostics"]["endpoint_gap"], .01)
        self.assertGreater(row["disguised"], 0)
        self.assertTrue(row["scores"]["live"]["table"])
        self.assertTrue(row["scores"]["direct"]["table"])
        self.assertFalse(row["scores"]["unfiltered"]["table"])
        raw["hidden"] = raw["visible"]
        with self.assertRaises(ValueError):
            rescore(FIXTURE, raw)


if __name__ == "__main__":
    unittest.main()

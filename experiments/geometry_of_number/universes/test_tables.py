"""Development-only checks of R-U1 tables, independent of the dynamics."""

import json
import unittest

import numpy as np

from .tables import NAMES, incidence, make, summarize


class TestTables(unittest.TestCase):
    def test_anonymization_and_products(self):
        for n in (8, 16):
            self.assertFalse(np.array_equal(make(n, 31)["ids"], make(n, 32)["ids"]))
            for seed in (31, 32):
                world = make(n, seed)
                ids = world["ids"]
                np.testing.assert_array_equal(np.sort(ids), np.arange(n))
                for key, copy in make(n, seed).items():
                    np.testing.assert_array_equal(world[key], copy)
                for x in range(n):
                    for y in range(n):
                        a, b = ids[x], ids[y]
                        z = x ^ y
                        traded = {x % 4, y % 4} == {1, 2} and max(x, y) < 8
                        swap = {x, y} in ({1, 2}, {1, 4})
                        self.assertEqual(world["xor"][a, b], ids[z])
                        self.assertEqual(world["trade"][a, b], ids[z ^ 4 if traded else z])
                        self.assertEqual(world["cyclic"][a, b], ids[(x + y) % n])
                        self.assertEqual(world["broken"][a, b], ids[z ^ 6 if swap else z])

    def test_incidence_order_and_gram(self):
        for n in (8, 16):
            eye = np.eye(n)
            world = make(n, 31)
            for name in NAMES:
                t = world[name]
                B = incidence(t)
                self.assertEqual(B.dtype, np.float64)
                expected = eye[:, None, :] + eye[None, :, :] - eye[t]
                np.testing.assert_array_equal(B, expected.reshape(n * n, n))
                residual = B.T @ B - (3 * n * eye - 2)
                self.assertEqual(np.count_nonzero(residual), 8 if name == "broken" else 0)

    def test_diagnostics_and_nonisomorphism(self):
        for n in (8, 16):
            for seed in (31, 32):
                world = make(n, seed)
                stats = summarize(world)
                self.assertEqual(json.loads(json.dumps(stats, allow_nan=False)), stats)
                neutral, a, b = world["ids"][:3]
                t = world["trade"]
                self.assertEqual(t[t[a, a], b], b)
                self.assertEqual(t[a, t[a, b]], world["ids"][6])
                self.assertNotEqual(b, world["ids"][6])
                for name in NAMES:
                    info = stats[name]
                    self.assertEqual(info["identity"], neutral)
                    self.assertEqual(info["diagonal_identity_count"], 2 if name == "cyclic" else n)
                    self.assertEqual(info["output_counts"], [n] * n)
                    self.assertTrue(info["commutative"])
                    self.assertEqual(info["nonidentity_operand_matches"], 0)
                    self.assertEqual(info["latin"], name != "broken")
                    for key in ("nonlatin_rows", "nonlatin_columns", "gram_max_abs"):
                        self.assertEqual(info[key], 2 if name == "broken" else 0)
                    failures = {"xor": 0, "cyclic": 0, "trade": 96 if n == 8 else 352,
                                "broken": 76 if n == 8 else 204}
                    self.assertEqual(info["associativity_failures"], failures[name])
                self.assertEqual(stats["trade"]["changes_from_xor"], 8)
                self.assertEqual(stats["broken"]["changes_from_xor"], 4)


if __name__ == "__main__":
    unittest.main()

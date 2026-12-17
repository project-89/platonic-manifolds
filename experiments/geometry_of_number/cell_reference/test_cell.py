"""Small exact certificates. No evolution, sampled inputs or numerical eigensolver."""
import unittest

import numpy as np

from .cell import adjacency, projector, vertices


def remainder(coeffs, d, c):
    """Reduce a descending integer polynomial mod z² − dz − c, return linear, constant."""
    a, b = 0, 0
    for coeff in coeffs:
        a, b = d * a + b, c * a + coeff
    return a, b


class CellTest(unittest.TestCase):
    def test_edges(self):
        x, y = vertices()
        self.assertEqual(x.shape, (120, 4))
        self.assertEqual(len({tuple(row) for row in np.column_stack([x, y])}), 120)
        a = adjacency()
        self.assertTrue(np.array_equal(a, a.T))
        self.assertFalse(np.any(a.diagonal()))
        self.assertTrue(np.all(a.sum(axis=1) == 12))
        self.assertEqual(int(a.sum()), 1440)

    def test_two_real_branches(self):
        x, y = vertices()
        a = adjacency()
        i = np.eye(4, dtype=np.int64)
        for left, right in [(x.T @ x, 72 * i), (y.T @ y, 48 * i), (x.T @ y, -24 * i),
                            (a @ x, 6 * y), (a @ y, 6 * (x + y))]:
            self.assertTrue(np.array_equal(left, right))

    def test_projector_and_complement(self):
        a = adjacency()
        n, q = projector()
        i = np.eye(120, dtype=np.int64)
        self.assertTrue(np.array_equal(n, n.T))
        self.assertTrue(np.array_equal(n @ n, q * n))
        self.assertEqual(np.trace(n), 8 * q)
        self.assertFalse(np.any((a @ a - 6 * a - 36 * i) @ n))

        # Every complementary mode must be a root of this polynomial.
        residual = q * i - n
        for root in (-3, -2, 0, 3, 12):
            residual = a @ residual - root * residual
        self.assertFalse(np.any(a @ (a @ residual - 4 * residual) - 16 * residual))

    def test_no_additional_returns(self):
        # Polynomials in adjacency z, scaled by powers of 6 to clear denominators.
        target = [1, -6, -36]
        reflected = [1, 6, -36]
        tenth = [b * 6**j for j, b in enumerate([1, 0, -9, 0, 28, 0, -35, 0, 15, 0, -2])]
        for poly in (target, reflected, tenth):
            for root in (-3, -2, 0, 3, 12):
                self.assertNotEqual(np.polyval(poly, root), 0)
            # The remaining quadratic z² − 4z − 16 is irreducible over Q.
            self.assertNotEqual(remainder(poly, 4, 16), (0, 0))
        self.assertEqual(remainder(tenth, 6, 36), (0, 0))
        self.assertNotEqual(remainder(reflected, 6, 36), (0, 0))


if __name__ == "__main__":
    unittest.main()

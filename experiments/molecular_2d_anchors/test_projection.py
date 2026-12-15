import unittest
import numpy as np
from .projection import SIZES, PATHS, select, polar, decoder_jobs
from experiments.molecular_2d_matrix.views import rotate


class TestFit(unittest.TestCase):
    def test_nested(self):
        for path in range(PATHS):
            prev = set(range(768))
            for n in SIZES:
                ix, swap = select(path, n)
                self.assertTrue(set(ix) <= prev)
                self.assertEqual(len(set(ix)), n)
                if n > 1:
                    self.assertEqual(set(ix), set(swap))
                    self.assertFalse(np.any(ix == swap))
                prev = set(ix)
        self.assertEqual(len(set(decoder_jobs())), 31)

    def test_nullspace(self):
        basis = np.eye(5)
        a, length, r = polar(basis[:2], basis[2:4], basis)
        self.assertEqual(r, 2)
        np.testing.assert_allclose(a[:2], basis[2:4])
        np.testing.assert_allclose(length, [1,1,0,0,0])
        np.testing.assert_allclose(a[2:], 0)

    def test_complete(self):
        rng = np.random.default_rng(84)
        x, y, q = rng.normal(size=(3,30,12))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        p, length, r = polar(x, y, q)
        self.assertEqual(r, 12)
        np.testing.assert_allclose(length, 1)
        np.testing.assert_allclose(p, q @ rotate(x,y)[0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
